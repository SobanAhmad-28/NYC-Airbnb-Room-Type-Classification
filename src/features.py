"""Feature engineering and preprocessing for the NYC Airbnb room type model.

Everything the saved pipeline needs at prediction time lives in this module,
so joblib can load the artifact in Streamlit (and later FastAPI) as long as
this package is importable.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "price",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
    "log_price",
    "has_reviews",
    "log_total_minimum_cost",
    "single_listing_host",
    "professional_host",
    "available_all_year",
    "never_available",
    "long_minimum_stay",
    "days_since_last_review",
    "reviewed_last_90_days",
    "log_price_to_neighbourhood_median",
    "log_price_to_borough_median",
    "log_neighbourhood_listing_count",
]

CATEGORICAL_FEATURES = ["neighbourhood_group", "neighbourhood"]


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns at quantiles learned from training data only.

    This keeps outlier capping inside the pipeline, so cross-validation
    folds and the test set never leak into the cap values.
    """

    def __init__(self, quantile=0.99):
        self.quantile = quantile

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.upper_ = np.nanquantile(X, self.quantile, axis=0)
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.upper_)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Build derived features from raw listing columns.

    Neighbourhood and borough median prices are learned from the training
    data only. Unseen neighbourhoods fall back to the borough median, then
    to the global median.
    """

    def fit(self, X, y=None):
        df = pd.DataFrame(X).copy()
        self.neighbourhood_median_ = df.groupby("neighbourhood")["price"].median()
        self.borough_median_ = df.groupby("neighbourhood_group")["price"].median()
        self.global_median_ = float(df["price"].median())
        self.neighbourhood_count_ = df.groupby("neighbourhood").size()
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()

        df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
        df["log_price"] = np.log1p(df["price"].clip(lower=0))
        df["has_reviews"] = (df["number_of_reviews"] > 0).astype(int)
        df["log_total_minimum_cost"] = np.log1p(
            df["price"].clip(lower=0) * df["minimum_nights"].clip(lower=0)
        )
        df["single_listing_host"] = (df["calculated_host_listings_count"] == 1).astype(int)
        df["professional_host"] = (df["calculated_host_listings_count"] >= 5).astype(int)
        df["available_all_year"] = (df["availability_365"] == 365).astype(int)
        df["never_available"] = (df["availability_365"] == 0).astype(int)
        df["long_minimum_stay"] = (df["minimum_nights"] >= 30).astype(int)

        if "days_since_last_review" not in df.columns:
            last = pd.to_datetime(df.get("last_review"), errors="coerce")
            df["days_since_last_review"] = (
                pd.Timestamp("2019-07-08") - last
            ).dt.days
        df["days_since_last_review"] = df["days_since_last_review"].fillna(999)
        df["reviewed_last_90_days"] = (df["days_since_last_review"] <= 90).astype(int)

        neigh_median = df["neighbourhood"].map(self.neighbourhood_median_)
        borough_median = df["neighbourhood_group"].map(self.borough_median_)
        neigh_median = neigh_median.fillna(borough_median).fillna(self.global_median_)
        borough_median = borough_median.fillna(self.global_median_)

        df["log_price_to_neighbourhood_median"] = np.log1p(df["price"].clip(lower=0)) - np.log1p(
            neigh_median.clip(lower=0)
        )
        df["log_price_to_borough_median"] = np.log1p(df["price"].clip(lower=0)) - np.log1p(
            borough_median.clip(lower=0)
        )
        df["log_neighbourhood_listing_count"] = np.log1p(
            df["neighbourhood"].map(self.neighbourhood_count_).fillna(0)
        )

        return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor():
    """ColumnTransformer for the engineered feature frame."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", QuantileClipper(quantile=0.99)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", sparse_output=False,
                                  handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
