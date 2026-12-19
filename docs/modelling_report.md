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
