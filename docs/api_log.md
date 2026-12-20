# API log (Part F)

Server started from the repository root with:

```
.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

Each request below was sent to the running server by `python -m src.api_log`; the time is the full round trip measured by the client.

### GET /health -> 200 (73.9 ms)

Request:

```json
(no body)
```

Response:

```json
{
  "status": "ok",
  "model_version": "v2",
  "model": "Tuned XGBoost",
  "risk_threshold": 0.2
}
```

### POST /predict-risk -> 200 (549.1 ms)

Request:

```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "refund_requested": 0,
  "is_high_value_order": true
}
```

Response:

```json
{
  "order_id": "ORD001627",
  "refund_risk": 0.21560931205749512,
  "risk_threshold": 0.2,
  "high_risk": true
}
```

### POST /predict-risk -> 200 (59.8 ms)

Request:

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "refund_requested": 1,
  "is_high_value_order": false
}
```

Response:

```json
{
  "order_id": "ORD000266",
  "refund_risk": 0.7254903316497803,
  "risk_threshold": 0.2,
  "high_risk": true
}
```

### POST /predict-risk -> 422 (5.3 ms)

Request:

```json
{
  "order_id": "ORD12",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 0,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "refund_requested": 0,
  "is_high_value_order": true
}
```

Response:

```json
{
  "detail": [
    {
      "type": "string_pattern_mismatch",
      "loc": [
        "body",
        "order_id"
      ],
      "msg": "String should match pattern '^ORD\\d{6}$'",
      "input": "ORD12",
      "ctx": {
        "pattern": "^ORD\\d{6}$"
      }
    },
    {
      "type": "greater_than",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than 0",
      "input": 0,
      "ctx": {
        "gt": 0
      }
    }
  ]
}
```

### POST /triage -> 200 (14593.1 ms)

Request:

```json
{
  "text": "my order has not arrived and it is late"
}
```

Response:

```json
{
  "category": "late_delivery",
  "confidence": 0.9853341579437256
}
```

### POST /triage -> 200 (53.6 ms)

Request:

```json
{
  "text": "money was deducted but the payment failed"
}
```

Response:

```json
{
  "category": "payment_failure",
  "confidence": 0.9831169843673706
}
```

### POST /triage -> 422 (8.6 ms)

Request:

```json
{
  "text": ""
}
```

Response:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

### POST /ask -> 200 (61.3 ms)

Request:

```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "demo"
}
```

Response:

```json
{
  "session_id": "demo",
  "answer": "Hello Aarav, how can I help with your order today? [MEMORY]",
  "tools": [],
  "trace": [
    {
      "thought": "R5: a greeting with no question, so greet from the key facts.",
      "action": "none",
      "action_input": "None",
      "observation": "greeting"
    },
    {
      "thought": "Observe: build the prompt from the tool results and memory and ask the mock LLM.",
      "action": "mock_llm",
      "action_input": "Hi, I am Aarav from Pune.",
      "observation": "Hello Aarav, how can I help with your order today? [MEMORY]"
    }
  ]
}
```

### POST /ask -> 200 (245.4 ms)

Request:

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo"
}
```

Response:

```json
{
  "session_id": "demo",
  "answer": "Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01]",
  "tools": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "trace": [
    {
      "thought": "R4: order ORD000266 is involved, so look it up first.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": "{'order_id': 'ORD000266', 'city': 'Bengaluru', 'payment_mode': 'UPI', 'promised_eta_min': 30, 'actual_delivery_min': 134, 'delay_min': 104, 'order_value_inr': 406.0, 'membership_level': 'Gold'}"
    },
    {
      "thought": "R4: the order exists, so apply policy P01 to its delay.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": "{'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'}"
    }
  ]
}
```

### POST /ask -> 422 (4.0 ms)

Request:

```json
{
  "session_id": "demo"
}
```

Response:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "message"
      ],
      "msg": "Field required",
      "input": {
        "session_id": "demo"
      }
    }
  ]
}
```

## Batch versus real-time

| mode | orders | total time (ms) | time per order (ms) |
|---|---|---|---|
| predict_one (real-time), average of 100 calls | 100 | 3158.8 | 31.588 |
| predict_batch (batch), one call | 4000 | 2332.7 | 0.5832 |

Batch suits work that can wait and covers many orders at once: for example a nightly list of yesterday's high-risk orders for the care team to check before customers complain, or a weekly refund-risk report. Real-time suits a customer who is waiting: a live chat message on /ask, ticket routing on /triage, or scoring one order the moment a complaint arrives on /predict-risk. Batch is far cheaper per order because the model and features load once, while real-time pays that cost on every call but answers in well under a second.
