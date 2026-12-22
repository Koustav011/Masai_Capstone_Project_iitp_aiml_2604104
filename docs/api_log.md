# API log (Part F)

Server started from the repository root with:

```
.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

Each request below was sent to the running server by `python -m src.api_log`; the time is the full round trip measured by the client.

### GET /health -> 200 (124.5 ms)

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

### POST /predict-risk -> 200 (322.2 ms)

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

### POST /predict-risk -> 200 (128.7 ms)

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

### POST /predict-risk -> 422 (4.5 ms)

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
  "weather": "Snow",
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
      "type": "literal_error",
      "loc": [
        "body",
        "weather"
      ],
      "msg": "Input should be 'Clear' or 'Rain'",
      "input": "Snow",
      "ctx": {
        "expected": "'Clear' or 'Rain'"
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

### POST /triage -> 200 (10253.7 ms)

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

### POST /triage -> 200 (23.5 ms)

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

### POST /triage -> 422 (3.2 ms)

Request:

```json
{
  "text": "   "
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
      "input": "   ",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

### POST /ask -> 200 (62.5 ms)

Request:

```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "demo-1797961122"
}
```

Response:

```json
{
  "session_id": "demo-1797961122",
  "answer": "Hello Aarav, how can I help with your order today? [MEMORY]",
  "tools": [],
  "trace": [
    {
      "thought": "R6: only a greeting, so greet from the key facts.",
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

### POST /ask -> 200 (188.8 ms)

Request:

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo-1797961122"
}
```

Response:

```json
{
  "session_id": "demo-1797961122",
  "answer": "Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01]",
  "tools": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "trace": [
    {
      "thought": "R3: order ORD000266 is involved, so look it up first.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": "{'order_id': 'ORD000266', 'city': 'Bengaluru', 'payment_mode': 'UPI', 'promised_eta_min': 30, 'actual_delivery_min': 134, 'delay_min': 104, 'order_value_inr': 406.0, 'membership_level': 'Gold'}"
    },
    {
      "thought": "R3: the order exists, so apply policy P01 to its delay.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": "{'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'}"
    },
    {
      "thought": "R3: score the refund risk so a person can review risky orders.",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": "{'order_id': 'ORD000266', 'refund_risk': 0.7255, 'threshold': 0.2, 'high_risk': True}"
    },
    {
      "thought": "Observe: build the prompt from the tool results and memory and ask the mock LLM.",
      "action": "mock_llm",
      "action_input": "My order ORD000266 was very late.",
      "observation": "Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01]"
    }
  ]
}
```

### POST /ask -> 422 (2.8 ms)

Request:

```json
{
  "session_id": "demo-1797961122"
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
        "session_id": "demo-1797961122"
      }
    }
  ]
}
```

## Batch versus real-time

| mode | orders | total time (ms) | time per order (ms) |
|---|---|---|---|
| predict_one (real-time), average of 100 calls | 100 | 6664.8 | 66.648 |
| predict_batch (batch), one call | 4000 | 2223.3 | 0.5558 |

Largest difference between predict_one and predict_batch over these 100 orders, in memory: 0.0e+00 (limit 1e-9). Largest difference after saving to CSV and reading back: 3.0e-08 (limit 1e-6).

- Batch suits work that can wait: a nightly list of high-risk orders for the care team to check first.
- Real-time suits a waiting customer: a chat message on /ask, routing on /triage, one order on /predict-risk.
- Batch is far cheaper per order because the model, segments and features are loaded once for the whole file.
- Real-time pays that cost on every call. The first /triage call took 10.3 s because it loads the embedding model; the next took 24 ms, so warm the server up before customers use it.
