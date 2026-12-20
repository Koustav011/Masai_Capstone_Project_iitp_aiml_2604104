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

K = 3 has the highest silhouette score of 0.700, followed by K = 4 with 0.582.Inertia drops by 68.4% from K = 2 to 3 and only 22.2% from K = 3 to 4. This shows that adding more groups after K = 3 gives less improvement.The three groups represent new and occasional customers, regular customers and customers who place high-value orders.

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

Always predicting no refund gives test accuracy 0.89375 but catches 0 of the 85 refund requests. WRITE TWO SENTENCES: why is accuracy a poor measure for this problem?

Logistic regression (StandardScaler fitted on the training part only, inside a pipeline), test set, threshold 0.5:

| Actual / Predicted | No refund | Refund |
|---|---|---|
| No refund | TN = 713 | FP = 2 |
| Refund | FN = 66 | TP = 19 |

Precision 0.9048, recall 0.2235, F1 0.3585, ROC AUC 0.7900.

## B4. Random forest, XGBoost and 5-fold cross-validation

5-fold stratified CV on the training part (ROC AUC), then test metrics at threshold 0.5. gap = train AUC minus CV AUC.

| | train_auc | cv_auc_mean | cv_auc_std | gap | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.791 | 0.763 | 0.028 | 0.028 | 0.905 | 0.224 | 0.358 | 0.79 |
| Random forest | 1.0 | 0.738 | 0.017 | 0.262 | 0.889 | 0.188 | 0.311 | 0.736 |
| XGBoost | 1.0 | 0.717 | 0.015 | 0.283 | 0.75 | 0.212 | 0.33 | 0.712 |

Random forest out-of-bag accuracy: 0.9038.

Random Forest and XGBoost showed signs of overfitting as both scored nearly 1.0 on training data but had much lower cross-validation scores, with a gap of around 0.27. Logistic Regression performed better with the highest CV AUC of 0.763 and the smallest gap of 0.028.
