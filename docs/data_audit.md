# Data audit

Command: `python -m src.reports`

## Raw orders (data/raw/orders.csv, before any cleaning)

- Shape: 4080 rows x 21 columns
- Fully duplicated rows: 80
- Distinct order_id values: 4000
- Distinct customers: 1048

### Column types and missing values

| | dtype | missing |
|---|---|---|
| order_id | object | 0 |
| customer_id | object | 0 |
| order_date | object | 0 |
| order_hour | int64 | 0 |
| city | object | 0 |
| city_tier | object | 0 |
| cuisine_category | object | 0 |
| membership_level | object | 0 |
| payment_mode | object | 0 |
| weather | object | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

### Numeric summary (df.describe())

| | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| order_hour | 4080.0 | 17.283 | 3.78 | 10.0 | 14.0 | 18.0 | 20.0 | 23.0 |
| items_count | 4080.0 | 3.589 | 1.584 | 1.0 | 2.0 | 3.0 | 5.0 | 9.0 |
| order_value_inr | 4080.0 | 397.344 | 370.4 | 95.0 | 244.75 | 312.0 | 430.0 | 8874.0 |
| delivery_distance_km | 4080.0 | 4.132 | 2.369 | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 |
| promised_eta_min | 4080.0 | 36.512 | 9.917 | 15.0 | 29.0 | 35.0 | 42.0 | 80.0 |
| actual_delivery_min | 4080.0 | 50.958 | 18.84 | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 |
| restaurant_rating | 3911.0 | 4.084 | 0.492 | 2.5 | 3.7 | 4.1 | 4.4 | 5.0 |
| customer_age | 3885.0 | 40.798 | 13.889 | 18.0 | 28.0 | 41.0 | 53.0 | 65.0 |
| customer_tenure_days | 4080.0 | 557.574 | 293.422 | 3.0 | 417.75 | 588.0 | 755.0 | 1309.0 |
| orders_last_90d | 4080.0 | 10.913 | 5.775 | 1.0 | 5.0 | 13.0 | 15.0 | 22.0 |
| avg_order_value_inr | 4080.0 | 370.72 | 184.174 | 156.0 | 262.0 | 298.5 | 355.0 | 963.0 |
| refund_requested | 4080.0 | 0.107 | 0.309 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 |

## Cleaning (src/data.py: clean_orders)

| Check | Raw | After removing exact duplicates | Cleaned |
|---|---|---|---|
| Rows | 4080 | 4000 | 4000 |
| Missing restaurant_rating | 169 | 165 | 0 |
| Missing customer_age | 195 | 189 | 0 |
| Duplicate rows | 80 | 0 | 0 |
| Distinct order_id | 4000 | 4000 | 4000 |

### Duplicates

Exact duplicate rows are removed, keeping the first copy. All 21 columns, including order_id, were identical, so the extra copies were removed to avoid double counting.

### Dates

order_date is parsed with the explicit format %d-%m-%Y (DD-MM-YYYY).

### Missing values

- restaurant_rating: filled with the median, 4.1. The median rating of 4.1 was used to fill missing values as ratings ranged from 2.5 to 5 with only a slight skew.
- customer_age: filled with the median, 41.0. The median age of 41 was used to fill missing values as it represents a typical age and is less affected by extreme values.
- Trade-off: filling with one value reduces variation and can hide group differences.

### High-value orders

IQR fences for order_value_inr: -31.0 to 705.0. is_high_value_order flags 410 orders (10.25%), far more than the 8 injected extreme values. The 410 outliers accounted for 10.25% of total orders. Since most were genuine high-value orders, they were flagged and retained to avoid losing useful data.

### Known data limitation

The synthetic orders do not always follow the policy handbook. For example, ORD003542 is a Cash on Delivery order worth INR 8,303, above the INR 2,000 cash cap in policy P06. It is kept as it is and reported here.

## Features (src/features.py: build_features)

orders_features.csv has 4000 rows and 44 columns.

### Distance bands

Edges in km: [0, 2) short, [2, 5) local, [5, 8) medium, [8, infinity) long. The left edge is included, so exactly 2, 5 and 8 km fall into the higher band, and every order lands in one band.

| | orders |
|---|---|
| short | 676 |
| local | 2098 |
| medium | 925 |
| long | 301 |

### Membership level encoding

Mapping: Basic = 0, Silver = 1, Gold = 2. Alphabetical coding gives Basic = 0, Gold = 1 and Silver = 2, which puts Gold below Silver. A model would then read the middle level as the highest, although Gold is the top membership.

### No scaling here

build_features does not scale any column; scaling is fitted inside modelling in Part B. Scaling was done using only the training data to prevent information from the test data from entering the training process.

Known simplification: the medians used for filling, the IQR fences, and (in Part B) the customer segments are computed on all 4,000 orders before the train/test split, so test rows have a small influence on these shared statistics.
