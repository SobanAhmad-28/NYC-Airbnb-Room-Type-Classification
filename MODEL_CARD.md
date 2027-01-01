# Model Card — NYC Airbnb Room Type Classifier

## Model
- **Algorithm:** Random Forest, hyperparameters tuned with Optuna (TPE sampler, 20 trials, macro F1 objective)
- **Best parameters:** `n_estimators=400`, `max_depth=22`, `min_samples_split=9`, `min_samples_leaf=1`, `max_features=0.5`, `class_weight='balanced_subsample'`
- **Deployment variant:** 200 trees with the same other parameters, engineered features and in-pipeline outlier capping; its own metrics are recorded in `model/model_metadata.json`

## Training data
- New York City Airbnb Open Data (Kaggle), 2019 snapshot, 48,895 listings
- Target distribution: Entire home/apt 52.0%, Private room 45.7%, Shared room 2.4%
- 80/20 stratified train/test split; test set used only for final evaluation

## Intended use
Estimate the likely room type of an **existing** NYC Airbnb listing from its attributes, to flag possible mislabelling as a data-quality check.

## Out of scope
- Pricing advice or revenue estimation
- Predicting room type for brand-new listings with no review/availability history
- Current-market decisions — the data is from 2019 and the market has changed

## Leakage decisions
- Dropped `name` (titles often state the room type), `id`, `host_id`, `host_name`
- All preprocessing (imputation, encoding, scaling, outlier capping) is fitted inside the pipeline on training data only
- Neighbourhood median prices are learned from training data only, with borough/global fallback

## Evaluation (notebook model, held-out test set)
- Accuracy **0.8635**, macro F1 **0.7625**
- Entire home/apt F1 0.88 · Private room F1 0.85 · Shared room precision 0.75, recall 0.44, F1 0.55
- Dummy majority-class baseline: accuracy 0.520, macro F1 0.228
- XGBoost challenger: test macro F1 0.7555, Shared recall 0.53 / precision 0.51

## Limitations
- Shared room is only 2.4% of the data and remains the weakest class
- Listings from the same host can appear in both train and test sets
- Scores are Random Forest vote fractions, not calibrated probabilities
- 2019 snapshot: prices, regulations and host behaviour have since changed (data drift)
