# Model registry

| | file | model | training data | key hyperparameters | test ROC AUC | test F1 @0.5 | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | Logistic regression (untuned) | orders_model.csv (80% train split) | C=1.0 | 0.79 | 0.358 | 2026-12-20 |
| v2 | models/model_v2.pkl | Tuned XGBoost | orders_model.csv (80% train split) | max_depth=4, learning_rate=0.0188, n_estimators=120, subsample=0.7802, colsample_bytree=0.837, min_child_weight=7 | 0.781 | 0.33 | 2026-12-20 |

v2 is served with RISK_THRESHOLD = 0.2 (see src/predict.py).
