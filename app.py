"""NYC Airbnb Room Type Classifier — Streamlit app.

Predicts the likely room type of an existing NYC Airbnb listing and flags
possible mislabelling. Trained on the 2019 NYC Airbnb Open Data snapshot.
"""

import json
import os
import sys

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "room_type_pipeline.joblib")
META_PATH = os.path.join(BASE, "model", "model_metadata.json")
NEIGH_PATH = os.path.join(BASE, "model", "neighbourhoods.json")

st.set_page_config(
    page_title="NYC Airbnb Room Type Classifier",
    page_icon="🏠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #0a0a0a; color: #f5f5f5; }
    h1, h2, h3 { color: #ffffff; letter-spacing: -0.02em; }
    .accent { color: #ff5a5f; }
    .subtitle { color: #bdbdbd; font-size: 1.05rem; margin-bottom: 1.2rem; }
    .result-card {
        background: #161616; border: 1px solid #2a2a2a; border-left: 4px solid #ff5a5f;
        border-radius: 12px; padding: 1.2rem 1.4rem; margin-top: 1rem;
    }
    .result-label { color: #9e9e9e; font-size: 0.85rem; text-transform: uppercase;
                    letter-spacing: 0.08em; }
    .result-value { color: #ffffff; font-size: 2rem; font-weight: 700; }
    .metric-card {
        background: #161616; border: 1px solid #2a2a2a; border-radius: 12px;
        padding: 1rem; text-align: center;
    }
    .metric-value { color: #ff5a5f; font-size: 1.6rem; font-weight: 700; }
    .metric-label { color: #9e9e9e; font-size: 0.85rem; }
    div[data-testid="stForm"] {
        background: #111111; border: 1px solid #262626; border-radius: 14px;
        padding: 1.2rem;
    }
    .stButton > button, .stFormSubmitButton > button {
        background: #ff5a5f; color: #ffffff; border: none; border-radius: 8px;
        font-weight: 600;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: #e04a4f; color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Preparing model (first load can take a few minutes)...")
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    # Fallback for hosts where the binary artifact is not in the repo:
    # download the public dataset and train the same pipeline once.
    import kagglehub
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    from src.features import FeatureBuilder, build_preprocessor

    dataset_dir = kagglehub.dataset_download(
        "dgomonov/new-york-city-airbnb-open-data")
    csv_path = os.path.join(dataset_dir, "AB_NYC_2019.csv")
    raw = pd.read_csv(csv_path)
    df = raw.drop(columns=["id", "name", "host_id", "host_name"])
    X_train, _, y_train, _ = train_test_split(
        df.drop(columns=["room_type"]), df["room_type"],
        test_size=0.2, random_state=42, stratify=df["room_type"])
    pipeline = Pipeline([
        ("features", FeatureBuilder()),
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=200, max_depth=22, min_samples_split=9,
            min_samples_leaf=1, max_features=0.5,
            class_weight="balanced_subsample", n_jobs=-1, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


@st.cache_data
def load_json(path):
    with open(path) as f:
        return json.load(f)


neighbourhoods = load_json(NEIGH_PATH)
metadata = load_json(META_PATH) if os.path.exists(META_PATH) else {}

st.markdown("# NYC Airbnb <span class='accent'>Room Type</span> Classifier",
            unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Enter an existing listing's details and the model estimates "
    "its likely room type — useful for spotting possibly mislabelled listings. "
    "Trained on the 2019 NYC Airbnb Open Data snapshot.</div>",
    unsafe_allow_html=True,
)

predict_tab, performance_tab, about_tab = st.tabs(
    ["🔮 Predict", "📊 Model Performance", "ℹ️ About & Limitations"]
)

PRESETS = {
    "Entire home example": dict(
        borough="Manhattan", neighbourhood="Upper West Side", price=220,
        minimum_nights=3, host_listings=1, reviews=45, reviews_per_month=1.2,
        availability=300, days_since_review=20),
    "Private room example": dict(
        borough="Brooklyn", neighbourhood="Williamsburg", price=75,
        minimum_nights=2, host_listings=2, reviews=80, reviews_per_month=2.0,
        availability=250, days_since_review=10),
    "Shared room example": dict(
        borough="Brooklyn", neighbourhood="Bushwick", price=35,
        minimum_nights=1, host_listings=8, reviews=150, reviews_per_month=3.5,
        availability=365, days_since_review=5),
}

with predict_tab:
    st.write("Try a preset, or fill the form yourself:")
    preset_cols = st.columns(3)
    for col, name in zip(preset_cols, PRESETS):
        if col.button(name, use_container_width=True):
            st.session_state["preset"] = PRESETS[name]
    preset = st.session_state.get("preset", PRESETS["Private room example"])

    borough = st.selectbox(
        "Borough", sorted(neighbourhoods.keys()),
        index=sorted(neighbourhoods.keys()).index(preset["borough"]))
    neigh_options = sorted(neighbourhoods[borough].keys())
    default_neigh = preset["neighbourhood"] if preset["neighbourhood"] in neigh_options \
        else neigh_options[0]
    neighbourhood = st.selectbox(
        "Neighbourhood", neigh_options, index=neigh_options.index(default_neigh))
    neigh_info = neighbourhoods[borough][neighbourhood]
    st.caption(
        f"{neighbourhood} median price in training data: "
        f"${neigh_info['median_price']:.0f} · {neigh_info['listings']} listings"
    )

    with st.form("listing_form"):
        left, right = st.columns(2)
        with left:
            st.markdown("**Price and stay**")
            price = st.number_input("Nightly price ($)", min_value=0, max_value=10000,
                                    value=int(preset["price"]))
            minimum_nights = st.number_input("Minimum nights", min_value=1, max_value=365,
                                             value=int(preset["minimum_nights"]))
            availability = st.slider("Availability (days per year)", 0, 365,
                                     int(preset["availability"]))
        with right:
            st.markdown("**Host and reviews**")
            host_listings = st.number_input("Host's total listings", min_value=1,
                                            max_value=500, value=int(preset["host_listings"]))
            reviews = st.number_input("Number of reviews", min_value=0, max_value=1000,
                                      value=int(preset["reviews"]))
            reviews_per_month = st.number_input(
                "Reviews per month", min_value=0.0, max_value=50.0,
                value=float(preset["reviews_per_month"]), step=0.1)
            never_reviewed = st.checkbox("Never reviewed", value=reviews == 0)
            days_since_review = st.number_input(
                "Days since last review", min_value=0, max_value=3000,
                value=int(preset["days_since_review"]), disabled=never_reviewed)

        with st.expander("Advanced: exact location"):
            latitude = st.number_input("Latitude", value=float(neigh_info["latitude"]),
                                       format="%.5f")
            longitude = st.number_input("Longitude", value=float(neigh_info["longitude"]),
                                        format="%.5f")

        submitted = st.form_submit_button("Predict room type", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{
            "neighbourhood_group": borough,
            "neighbourhood": neighbourhood,
            "latitude": latitude,
            "longitude": longitude,
            "price": price,
            "minimum_nights": minimum_nights,
            "number_of_reviews": 0 if never_reviewed else reviews,
            "reviews_per_month": 0.0 if never_reviewed else reviews_per_month,
            "calculated_host_listings_count": host_listings,
            "availability_365": availability,
            "days_since_last_review": 999 if never_reviewed else days_since_review,
        }])
        model = load_model()
        scores = model.predict_proba(row)[0]
        classes = list(model.named_steps["classifier"].classes_)
        best = classes[int(scores.argmax())]

        st.markdown(
            f"<div class='result-card'><div class='result-label'>Predicted room type</div>"
            f"<div class='result-value'>{best}</div></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        for cls, score in sorted(zip(classes, scores), key=lambda x: -x[1]):
            st.write(f"**{cls}** — {score:.1%}")
            st.progress(float(score))
        st.caption(
            "Scores are Random Forest vote fractions, not calibrated probabilities. "
            f"Your price (${price}) vs {neighbourhood} median "
            f"(${neigh_info['median_price']:.0f})."
        )
        st.map(pd.DataFrame({"lat": [latitude], "lon": [longitude]}), zoom=11)

with performance_tab:
    cols = st.columns(4)
    metrics = [
        ("Test accuracy", f"{metadata.get('test_accuracy', 0.8635):.4f}"),
        ("Test macro F1", f"{metadata.get('test_macro_f1', 0.7625):.4f}"),
        ("Dummy baseline F1", "0.228"),
        ("Training listings", "48,895"),
    ]
    for col, (label, value) in zip(cols, metrics):
        col.markdown(
            f"<div class='metric-card'><div class='metric-value'>{value}</div>"
            f"<div class='metric-label'>{label}</div></div>",
            unsafe_allow_html=True,
        )
    st.write("")
    st.markdown("### Per-class results (held-out test set)")
    st.dataframe(pd.DataFrame({
        "Class": ["Entire home/apt", "Private room", "Shared room"],
        "Precision": [0.88, 0.86, 0.51],
        "Recall": [0.89, 0.85, 0.53],
        "F1": [0.89, 0.85, 0.52],
    }), hide_index=True, use_container_width=True)
    st.caption(
        "Notebook model (400-tree Random Forest tuned with Optuna): test accuracy 0.8635, "
        "macro F1 0.7625, Shared room precision 0.75 / recall 0.44. XGBoost challenger: "
        "test macro F1 0.7555. Price is the most important feature (about 40% of total "
        "importance), followed by location."
    )

with about_tab:
    st.markdown(
        """
        ### About this project
        - **Dataset:** [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) (2019 snapshot, 48,895 listings)
        - **Model:** Random Forest tuned with Optuna, preprocessing inside a scikit-learn pipeline
        - **Intended use:** estimate the likely room type of an existing listing and flag possible mislabelling
        - **Code:** [GitHub repository](https://github.com/SobanAhmad-28/NYC-Airbnb-Room-Type-Classification)

        ### Limitations
        - Trained on 2019 data — current prices and host behaviour have changed, so treat
          predictions on today's listings with care.
        - Shared room is only 2.4% of the data, so it is the weakest class.
        - Listings from the same host can appear in both train and test data.
        - Scores are model vote fractions, not calibrated probabilities.
        """
    )
