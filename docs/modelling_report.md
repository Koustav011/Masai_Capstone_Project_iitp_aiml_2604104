# Modelling report (Part B)

Command: `python -c "from src.reports import write_modelling_report; write_modelling_report()"`

## B1. Customer segments (src/segments.py)

Inputs per customer (1,048 customers): orders_last_90d, avg_order_value_inr, customer_tenure_days, standardised, then K-Means with random_state=42 and n_init=20.

| | inertia | silhouette |
|---|---|---|
| 2 | 1473.634 | 0.534 |
| 3 | 465.906 | 0.7 |
| 4 | 362.448 | 0.582 |
| 5 | 305.233 | 0.578 |
| 6 | 260.35 | 0.492 |

K = 3 has the highest silhouette score of 0.700, followed by K = 4 with 0.582. Inertia drops by 68.4% from K = 2 to 3 and only 22.2% from K = 3 to 4. This shows that adding more groups after K = 3 gives less improvement. The three groups represent new and occasional customers, regular customers and customers who place high-value orders.
### Segment profiles

| | customers | mean_orders_last_90d | mean_avg_order_value_inr | mean_customer_tenure_days | orders | refunds | refund_rate_pct |
|---|---|---|---|---|---|---|---|
| Frequent regulars | 412.0 | 14.005 | 278.585 | 704.573 | 2605.0 | 258.0 | 9.904 |
| High basket buyers | 270.0 | 5.122 | 740.004 | 510.993 | 720.0 | 92.0 | 12.778 |
| New occasional buyers | 366.0 | 2.221 | 325.948 | 60.986 | 675.0 | 77.0 | 11.407 |

Refund rates describe the segments after fitting; refund_requested was not a clustering input.

## B2. Train/test split (src/train.py)

80/20 split of orders_model.csv, stratified on refund_requested, random_state=42. segment and distance_band are one-hot encoded; the model uses 40 input columns.

| | no_refund | refund | total | refund_pct |
|---|---|---|---|---|
| train | 2858.0 | 342.0 | 3200.0 | 10.688 |
| test | 715.0 | 85.0 | 800.0 | 10.625 |

## B3. Baselines

Always predicting no refund gives test accuracy 0.89375 but catches 0 of the 85 refund requests. About 89% of orders have no refund requests, so a model that always predicts no refund can still achieve high accuracy. However, it would miss all 85 refund requests, making accuracy alone a poor measure of model performance.

Logistic regression (StandardScaler fitted on the training part only, inside a pipeline), test set, threshold 0.5:

| Actual / Predicted | No refund | Refund |
|---|---|---|
| No refund | TN = 713 | FP = 2 |
| Refund | FN = 66 | TP = 19 |

Precision 0.9048, recall 0.2235, F1 0.3585, ROC AUC 0.7900.

## B4. Random forest, XGBoost and 5-fold cross-validation

5-fold stratified CV on the training part (ROC AUC), then test metrics at threshold 0.5. gap = train AUC minus CV AUC.

| | TN | FP | FN | TP | train_auc | cv_auc_mean | cv_auc_std | gap | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 713.0 | 2.0 | 66.0 | 19.0 | 0.791 | 0.763 | 0.028 | 0.028 | 0.905 | 0.224 | 0.358 | 0.79 |
| Random forest | 713.0 | 2.0 | 69.0 | 16.0 | 1.0 | 0.738 | 0.017 | 0.262 | 0.889 | 0.188 | 0.311 | 0.736 |
| XGBoost | 709.0 | 6.0 | 67.0 | 18.0 | 1.0 | 0.717 | 0.015 | 0.283 | 0.75 | 0.212 | 0.33 | 0.712 |

Random forest out-of-bag accuracy: 0.9038.

Random Forest and XGBoost showed signs of overfitting as both scored nearly 1.0 on training data but had much lower cross-validation scores, with a gap of around 0.27. Logistic Regression performed better with the highest CV AUC of 0.763 and the smallest gap of 0.028.

## B5. Tuning

Both searches use 5-fold stratified CV on the training part, scored on `average_precision`.

- Random forest, GridSearchCV over {'max_depth': [4, 8, 12], 'min_samples_leaf': [1, 5, 20]}: 9 combinations.
- XGBoost, RandomizedSearchCV with n_iter=20: 20 combinations.

Random forest best_params_: `{'max_depth': 8, 'min_samples_leaf': 20}`

XGBoost best_params_: `{'colsample_bytree': 0.837, 'learning_rate': 0.0188, 'max_depth': 4, 'min_child_weight': 7, 'n_estimators': 120, 'subsample': 0.7802}`

| | TN | FP | FN | TP | cv_avg_precision | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|---|---|---|
| Tuned random forest | 715.0 | 0.0 | 70.0 | 15.0 | 0.4 | 1.0 | 0.176 | 0.3 | 0.785 |
| Tuned XGBoost | 714.0 | 1.0 | 68.0 | 17.0 | 0.405 | 0.944 | 0.2 | 0.33 | 0.781 |
| Logistic regression (untuned) | 713.0 | 2.0 | 66.0 | 19.0 | 0.41 | 0.905 | 0.224 | 0.358 | 0.79 |

Champion: **Tuned XGBoost** (highest CV average precision of the two tuned models; test numbers were not used to choose).

Average precision was used because refund requests are less common, and accuracy alone can be misleading. Tuned XGBoost was selected as the best of the two tuned models, but its test AUC was slightly lower than that of untuned Logistic Regression.

## B6. Decision threshold with a cost

Champion probabilities on the test set. A false positive costs INR 15 (a check that was not needed) and a false negative costs INR 120 (a refund that was not prevented).

| | TP | FP | FN | TN | precision | recall | f1 | cost_inr |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 39.0 | 52.0 | 46.0 | 663.0 | 0.429 | 0.459 | 0.443 | 6300.0 |
| 0.3 | 26.0 | 16.0 | 59.0 | 699.0 | 0.619 | 0.306 | 0.409 | 7320.0 |
| 0.4 | 20.0 | 4.0 | 65.0 | 711.0 | 0.833 | 0.235 | 0.367 | 7860.0 |
| 0.5 | 17.0 | 1.0 | 68.0 | 714.0 | 0.944 | 0.2 | 0.33 | 8175.0 |

Cheapest threshold: **0.2**, saved as `RISK_THRESHOLD = 0.2` in `src/predict.py`.

A threshold of 0.2 was selected because missing a refund request costs more than a false alarm, reducing the total cost from INR 8,175 to INR 6,300. However, selecting the threshold on the test data may give overly optimistic results on new orders.

## B7. Regularization and interpretation

Logistic regression with standardised inputs, C=0.1, liblinear solver.

- L2: 0 of 40 coefficients are exactly zero.
- L1: 27 of 40 coefficients are exactly zero. L1 removes: `actual_delivery_min`, `delay_ratio`, `promised_eta_min`, `segment_New occasional buyers`, `customer_tenure_days`, `order_value_inr`, `delivery_distance_km`, `payment_mode_Cash on Delivery`, `payment_mode_Card`, `is_high_value_order`, `segment_Frequent regulars`, `distance_band_medium`, `is_weekend`, `order_month`, `membership_level_code`, `payment_mode_Wallet`, `cuisine_category_South Indian`, `distance_band_local`, `order_dayofweek`, `segment_High basket buyers`, `cuisine_category_North Indian`, `weather_Clear`, `weather_Rain`, `customer_age`, `city_tier_Metro`, `city_tier_Tier-2`, `value_per_item`.

Top 10 coefficients by size:

| | L2 coefficient | L1 coefficient |
|---|---|---|
| delay_min | 0.538 | 1.001 |
| restaurant_rating | -0.42 | -0.404 |
| actual_delivery_min | 0.398 | 0.0 |
| orders_last_90d | -0.179 | -0.069 |
| delay_ratio | 0.15 | 0.0 |
| items_count | 0.146 | 0.117 |
| promised_eta_min | -0.102 | 0.0 |
| payment_mode_UPI | -0.095 | -0.125 |
| segment_New occasional buyers | -0.08 | 0.0 |
| distance_band_long | 0.076 | 0.076 |

Random forest (untuned, 300 trees): top 10 features by impurity importance, with permutation importance on the test set (drop in ROC AUC, 10 repeats):

| | impurity | permutation_mean | permutation_std |
|---|---|---|---|
| delay_ratio | 0.11 | 0.032 | 0.016 |
| delay_min | 0.103 | 0.034 | 0.016 |
| actual_delivery_min | 0.088 | 0.007 | 0.007 |
| value_per_item | 0.054 | -0.004 | 0.008 |
| avg_order_value_inr | 0.053 | 0.002 | 0.007 |
| order_value_inr | 0.053 | -0.007 | 0.007 |
| delivery_distance_km | 0.051 | -0.01 | 0.009 |
| restaurant_rating | 0.051 | 0.024 | 0.01 |
| customer_tenure_days | 0.051 | -0.002 | 0.004 |
| promised_eta_min | 0.046 | -0.006 | 0.009 |

Delivery delay and restaurant rating were the most important factors, as customers are more likely to request refunds for late deliveries or poor service. Order value, distance and customer tenure ranked high, but shuffling their values had little effect on the model's performance.

## B8. Fairness check (city_tier)

Champion on the test set at `RISK_THRESHOLD = 0.2`.

| | test_orders | refunds | flagged_pct | recall | precision |
|---|---|---|---|---|---|
| Metro | 634.0 | 67.0 | 10.095 | 0.448 | 0.469 |
| Tier-2 | 166.0 | 18.0 | 16.265 | 0.5 | 0.333 |

- Demographic parity gap (share flagged as risky): 6.17 percentage points.
- Equalized odds: recall gap 0.0522, precision gap 0.1354.

Each gap was checked separately. Demographic parity gap (6.17 points): Tier-2 orders are flagged more often (16.3% vs 10.1%), which is acceptable because Tier-2 orders have longer delivery delays on average, a real refund driver. Recall gap (0.05): small, and Tier-2 recall is slightly higher (0.50 vs 0.45), so Tier-2 refund risks are not missed more often; acceptable. Precision gap (0.14): Tier-2 gets more false alarms (0.33 vs 0.47), so more Tier-2 orders get checks they do not need; acceptable for now as long as a flag only leads to a review, but it should be watched. All three gaps rest on only 18 Tier-2 refunds, so a few orders can change them; if any gap grows in monitoring, I would check the data for bias and retrain.

## B9. Versioning

`models/model_v1.pkl` is the untuned logistic regression baseline and `models/model_v2.pkl` is the champion. Both are saved with joblib together with their input columns, and `load_model("v1")` / `load_model("v2")` in `src/predict.py` load them.

| | file | model | training data | key hyperparameters | test ROC AUC | test F1 @0.5 | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | Logistic regression (untuned) | orders_model.csv (80% train split) | C=1.0 | 0.79 | 0.358 | 2026-12-20 |
| v2 | models/model_v2.pkl | Tuned XGBoost | orders_model.csv (80% train split) | max_depth=4, learning_rate=0.0188, n_estimators=120, subsample=0.7802, colsample_bytree=0.837, min_child_weight=7 | 0.781 | 0.33 | 2026-12-20 |

v2 is served with RISK_THRESHOLD = 0.2 (see src/predict.py).
