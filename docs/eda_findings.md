# EDA findings

Command: `python -m src.eda`. Data: the 4,000 unique orders (exact duplicates removed, missing values not yet filled).

## (a) Five-number summaries

| | min | Q1 | median | Q3 | max | skew |
|---|---|---|---|---|---|---|
| order_value_inr | 95.0 | 245.0 | 311.0 | 429.0 | 8874.0 | 12.594 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 | 1.065 |
| actual_delivery_min | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 | 2.599 |
| restaurant_rating | 2.5 | 3.7 | 4.1 | 4.4 | 5.0 | -0.137 |

Most skewed: **order_value_inr** (skew 12.59). The reason is a long right tail: 8 orders between INR 4,500 and INR 9,000 lie far above the rest (without them the skew is 1.95). The mean (INR 396) is above the median (INR 311) mostly because 18% of orders come from customers whose usual order is INR 500 or more; removing the 8 extreme orders only lowers the mean to INR 383.

## (b) Outliers by the 1.5 x IQR rule

| | IQR | lower_fence | upper_fence | outliers |
|---|---|---|---|---|
| order_value_inr | 184.0 | -31.0 | 705.0 | 410.0 |
| delivery_distance_km | 3.0 | -2.1 | 9.9 | 105.0 |
| actual_delivery_min | 20.0 | 9.0 | 89.0 | 105.0 |
| restaurant_rating | 0.7 | 2.65 | 5.45 | 12.0 |

## (c) Correlation with refund_requested (sorted by absolute value)

| | correlation |
|---|---|
| actual_delivery_min | 0.332 |
| restaurant_rating | -0.123 |
| order_hour | 0.078 |
| items_count | 0.05 |
| avg_order_value_inr | 0.037 |
| orders_last_90d | -0.036 |
| customer_tenure_days | -0.018 |
| delivery_distance_km | 0.016 |
| promised_eta_min | 0.014 |
| customer_age | -0.007 |
| order_value_inr | 0.003 |

## (d) Refund rate by group

### By city_tier

| | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Tier-2 | 817.0 | 107.0 | 13.097 |
| Metro | 3183.0 | 320.0 | 10.053 |

### By payment_mode

| | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Cash on Delivery | 694.0 | 84.0 | 12.104 |
| Wallet | 406.0 | 46.0 | 11.33 |
| Card | 743.0 | 80.0 | 10.767 |
| UPI | 2157.0 | 217.0 | 10.06 |

### By weather

| | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Rain | 770.0 | 113.0 | 14.675 |
| Clear | 3230.0 | 314.0 | 9.721 |

Refund requests are more common in rain (14.7%) than in clear weather (9.7%), and in Tier-2 cities (13.1%) than in Metro cities (10.1%). By payment mode, Cash on Delivery has the highest rate (12.1%) and UPI the lowest (10.1%).

In table (c), total delivery time (actual_delivery_min) has the strongest correlation, 0.332. The delay itself (actual minus promised minutes, built later as delay_min) is stronger still, 0.386. Rain and Tier-2 orders are later on average, which may partly explain their higher refund rates.
