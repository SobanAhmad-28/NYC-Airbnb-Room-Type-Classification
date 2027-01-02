# NYC Airbnb Room Type Classification

Predicting the `room_type` of a New York City Airbnb listing — **Entire home/apt**, **Private room**, or **Shared room** — from listing attributes such as price, location, availability, and review activity. A model like this is useful as a data-quality check: when the predicted room type strongly disagrees with the listed one, the listing may be mislabelled.

**Live demo:** https://nyc-airbnb-room-type-classifier.streamlit.app/

## Dataset

[New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) (Kaggle) — 48,895 listings × 16 columns.

The target is imbalanced:

| Room type | Listings | Share |
|---|---|---|
| Entire home/apt | 25,409 | 52.0% |
| Private room | 22,326 | 45.7% |
| Shared room | 1,160 | 2.4% |

Because of this imbalance, models are compared and tuned on **macro F1**, not accuracy alone.

## Approach

1. **EDA** — missing values, target distribution, univariate and bivariate analysis, geographic distribution, outliers.
2. **Cleaning** — dropped ID and free-text columns (`id`, `name`, `host_id`, `host_name`, `last_review`); filled missing `reviews_per_month` with 0 (no reviews yet); capped extreme `price` and `minimum_nights` values at the 99th percentile instead of deleting rows.
3. **Split** — 80/20 stratified train/test split. The test set stays untouched until final evaluation.
4. **Preprocessing** — a single `ColumnTransformer` + `Pipeline`: median imputation and scaling for numeric features, most-frequent imputation and one-hot encoding for categorical features. All preprocessing is fitted inside the pipeline, so there is no leakage during cross-validation.
5. **Model comparison** — Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting, each evaluated with 3-fold cross-validation on the training set.
6. **Tuning** — the best model (Random Forest) tuned with [Optuna](https://optuna.org/) using the TPE sampler, 20 trials, optimizing macro F1.
7. **Final evaluation** — classification report and confusion matrix on the held-out test set, then the full pipeline saved with `joblib`.
8. **Challenger check** — XGBoost tried with the same preprocessor; it matched Random Forest on CV but scored lower on test macro F1, so Random Forest stayed the final model.

## Results

Cross-validation macro F1 on the training set:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Dummy baseline (majority class) | 0.520 | 0.228 |
| Logistic Regression | 0.663 | 0.526 |
| Decision Tree | 0.785 | 0.655 |
| Gradient Boosting | 0.850 | 0.707 |
| Random Forest | 0.853 | 0.716 |
| Random Forest (Optuna-tuned) | — | 0.744 |
| XGBoost | — | 0.7439 |

Feature importance (grouped) shows price drives the model most (about 40% of total importance), followed by location — latitude (0.100), neighbourhood (0.099), and longitude (0.093).

Best Optuna parameters: `n_estimators=400`, `max_depth=22`, `min_samples_split=9`, `min_samples_leaf=1`, `max_features=0.5`, `class_weight='balanced_subsample'`.

**Held-out test set:** accuracy **0.8635**, macro F1 **0.7625**.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Entire home/apt | 0.88 | 0.89 | 0.88 | 5,082 |
| Private room | 0.85 | 0.86 | 0.85 | 4,465 |
| Shared room | 0.75 | 0.44 | 0.55 | 232 |

XGBoost was also tried with the same preprocessor and balanced sample weights: CV macro F1 0.7439, test accuracy 0.8639, test macro F1 0.7555. It caught more shared rooms (recall 0.53 vs 0.44) but with much lower precision (0.51 vs 0.75), so the tuned Random Forest stayed the final model.

Most errors are between Entire home/apt and Private room (1,170 listings confused between the two), because their price and location overlap. Shared room is the weak class — with only 2.4% of the data, the model catches 101 of 232 shared rooms and predicts most of the rest as Private room.

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook nyc_airbnb_room_type.ipynb
```

The notebook downloads the dataset automatically with `kagglehub`, so no manual download is needed. Note that the Optuna tuning cell runs 20 trials × 3 cross-validation folds and takes a while on CPU (about 45 minutes in Colab).

## Tech Stack

Python · pandas · NumPy · scikit-learn · Optuna · XGBoost · Matplotlib · Seaborn · joblib

## Limitations and Next Steps

- Shared room recall (0.44) is limited by the small class size; more shared-room data or a stronger imbalance strategy (for example, class-specific threshold tuning) is the main next step.
- Listings from the same host can appear in both train and test sets; a group-based split by host would give a stricter estimate.
- The outlier caps for `price` and `minimum_nights` were calculated on the full dataset before the split. The effect is small, but a stricter setup would learn the caps from training data only, inside the pipeline.
- One-hot encoding 221 neighbourhoods makes training slow; frequency or target encoding could speed it up.
