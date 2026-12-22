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

K = 3 has the highest silhouette score (0.700), followed by K = 4 (0.582). Inertia drops by 68.4% from K = 2 to 3 but only 22.2% from K = 3 to 4, so extra groups after 3 add little. The three groups are easy to describe: new and occasional customers, frequent regulars, and customers who place high-value orders.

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

Always predicting no refund gives test accuracy 0.89375 but catches 0 of the 85 refund requests. About 89% of orders have no refund request, so a model that never predicts a refund still looks accurate. It would miss all 85 refund requests, which are the cases the care team needs, so accuracy is a poor measure here.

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

Does the gap between training and cross-validated AUC suggest overfitting?

- Logistic regression: training AUC 0.791, CV AUC 0.763, gap 0.027: little sign of overfitting.
- Random forest: training AUC 1.000, CV AUC 0.738, gap 0.262: strong overfitting.
- XGBoost: training AUC 1.000, CV AUC 0.717, gap 0.283: strong overfitting.

Logistic regression has the highest CV AUC of the three untuned models.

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

Average precision was chosen because only about 1 order in 10 ends in a refund: it measures how well the model ranks those few refunds above the rest, while accuracy would reward predicting no refund every time.

Rule for the champion, which does not use any test score: only the two models tuned in this task compete, because the brief asks for them to be tuned and compared here. The untuned logistic regression is the reference baseline and is saved separately as model v1.

Limitation: the baseline's CV average precision (0.4096) is higher than the champion's (0.4050). Under a rule that let all three models compete, the highest of these scores would win, so tuning XGBoost did not bring a clear gain over the simple model on this data.

## B6. Decision threshold with a cost

Champion probabilities on the test set. A false positive costs INR 15 (a check that was not needed) and a false negative costs INR 120 (a refund that was not prevented).

| | TP | FP | FN | TN | precision | recall | f1 | cost_inr |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 39.0 | 52.0 | 46.0 | 663.0 | 0.429 | 0.459 | 0.443 | 6300.0 |
| 0.3 | 26.0 | 16.0 | 59.0 | 699.0 | 0.619 | 0.306 | 0.409 | 7320.0 |
| 0.4 | 20.0 | 4.0 | 65.0 | 711.0 | 0.833 | 0.235 | 0.367 | 7860.0 |
| 0.5 | 17.0 | 1.0 | 68.0 | 714.0 | 0.944 | 0.2 | 0.33 | 8175.0 |

Cheapest threshold: **0.2**, saved as `RISK_THRESHOLD = 0.2` in `src/predict.py`.

A missed refund costs 8 times as much as a false alarm, so a low threshold that catches more refunds is cheapest: INR 6,300 at 0.2, against INR 8,175 at 0.5. Limitation: the threshold was chosen on the test set, as the brief asks, so the cost on new orders may be higher.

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

Random forest out-of-bag score (accuracy): 0.9038.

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

Features with a real effect when shuffled: `delay_min`, `delay_ratio`, `restaurant_rating`, `actual_delivery_min`. This makes business sense: customers ask for refunds when food is late or comes from a poorly rated restaurant.

Features that carry no real signal here (shuffling them lowers ROC AUC by less than 0.005, or not at all): `value_per_item`, `avg_order_value_inr`, `order_value_inr`, `delivery_distance_km`, `customer_tenure_days`, `promised_eta_min`. They rank high on impurity only because they have many different values to split on. Correlated features can share an effect, so this describes this model, not every possible one.

## B8. Fairness check (city_tier)

Champion on the test set at `RISK_THRESHOLD = 0.2`.

| | test_orders | refunds | flagged_pct | recall | precision |
|---|---|---|---|---|---|
| Metro | 634.0 | 67.0 | 10.095 | 0.448 | 0.469 |
| Tier-2 | 166.0 | 18.0 | 16.265 | 0.5 | 0.333 |

- Demographic parity gap (share flagged as risky): 6.17 percentage points.
- Equalized odds: recall gap 0.0522, precision gap 0.1354.

- Demographic parity gap (6.17 points): 16.3% of Tier-2 orders are flagged against 10.1% of Metro orders. Acceptable, because Tier-2 orders are later on average (18.5 against 13.9 minutes of delay) and delay is a real refund driver.
- Recall gap (0.05): 0.50 for Tier-2 against 0.45 for Metro. Acceptable, because the gap is small.
- Precision gap (0.14): 0.33 for Tier-2 against 0.47 for Metro, so Tier-2 gets more false alarms. Acceptable only while a flag leads to a human check and nothing else.

All three gaps are indicative only: the test set has 18 refunds in 166 Tier-2 orders and 67 in 634 Metro orders.

Mitigation I would try if a gap were not acceptable: choose a separate threshold for each city tier, using cross-validated predictions on the training part only, so that both tiers get a similar false-alarm rate among orders with a similar delay.

## B9. Versioning

`models/model_v1.pkl` is the untuned logistic regression baseline and `models/model_v2.pkl` is the champion. Both are saved with joblib together with their input columns, and `load_model("v1")` / `load_model("v2")` in `src/predict.py` load them.

| | file | model | training data | key hyperparameters | test ROC AUC | test F1 @0.5 | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | Logistic regression (untuned) | orders_model.csv (80% train split) | C=1.0 | 0.79 | 0.358 | 2026-12-20 |
| v2 | models/model_v2.pkl | Tuned XGBoost | orders_model.csv (80% train split) | max_depth=4, learning_rate=0.0188, n_estimators=120, subsample=0.7802, colsample_bytree=0.837, min_child_weight=7 | 0.781 | 0.33 | 2026-12-20 |

v2 is served with RISK_THRESHOLD = 0.2 (see src/predict.py).
