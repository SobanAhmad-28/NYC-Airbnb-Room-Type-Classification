import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.features import FeatureBuilder, QuantileClipper


def sample_frame():
    return pd.DataFrame([{
        "neighbourhood_group": "Brooklyn",
        "neighbourhood": "Williamsburg",
        "latitude": 40.708,
        "longitude": -73.957,
        "price": 75,
        "minimum_nights": 2,
        "number_of_reviews": 80,
        "reviews_per_month": 2.0,
        "calculated_host_listings_count": 2,
        "availability_365": 250,
        "days_since_last_review": 10,
    }])


def test_clipper_learns_cap_from_training_data():
    clipper = QuantileClipper(quantile=0.99).fit(np.arange(100).reshape(-1, 1))
    assert clipper.transform(np.array([[500.0]]))[0, 0] < 100


def test_feature_builder_creates_expected_columns():
    builder = FeatureBuilder().fit(sample_frame())
    out = builder.transform(sample_frame())
    for col in ["log_price", "has_reviews", "log_price_to_neighbourhood_median"]:
        assert col in out.columns


def test_unseen_neighbourhood_falls_back():
    builder = FeatureBuilder().fit(sample_frame())
    row = sample_frame()
    row.loc[0, "neighbourhood"] = "Nowhere"
    out = builder.transform(row)
    assert out["log_price_to_neighbourhood_median"].notna().all()
