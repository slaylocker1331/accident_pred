# Accident Risk Prediction

Predicting road accident risk using a Decision Tree (with GridSearchCV) and XGBoost gradient boosting.

## Contents

- `decision_tree.ipynb` — preprocessing, Decision Tree grid search, and XGBoost model
- `train.csv` / `test.csv` — training and test datasets
- `sample_submission.csv` — submission format example
- `submission_dt_grid.csv` — predictions from the best Decision Tree
- `submission_gb.csv` — predictions from the XGBoost model

## Approach

1. Encode categorical features (`road_type`, `lighting`, `weather`, `time_of_day`) and boolean features.
2. Tune a `DecisionTreeRegressor` via `GridSearchCV` (5-fold CV, RMSE).
3. Compare against an `XGBRegressor` using cross-validated RMSE.
4. Generate clipped predictions (`[0, 1]`) for submission.
