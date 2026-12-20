"""Part E: the four tools the care agent can call. Each returns a dictionary and never raises on bad input."""
import re

import pandas as pd

ORDERS = "data/processed/orders_clean.csv"
SEGMENTS_FILE = "data/processed/customer_segments.csv"
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
_orders = None


def _load_orders():
    global _orders
    if _orders is None:
        _orders = pd.read_csv(ORDERS)
    return _orders


def _find_order(order_id):
    """Return (row, None) for a known order, or (None, error message)."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return None, f"'{order_id}' is not a valid order ID (ORD followed by exactly six digits)."
    match = _load_orders()[_load_orders()["order_id"] == order_id]
    if match.empty:
        return None, f"Order {order_id} was not found."
    return match.iloc[0], None


def get_order_details(order_id):
    """Look up an order in orders_clean.csv and return its key details, or {"error": ...}."""
    row, error = _find_order(order_id)
    if error:
        return {"error": error}
    return {"order_id": row["order_id"], "city": row["city"], "payment_mode": row["payment_mode"],
            "promised_eta_min": int(row["promised_eta_min"]),
            "actual_delivery_min": int(row["actual_delivery_min"]),
            "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
            "order_value_inr": float(row["order_value_inr"]), "membership_level": row["membership_level"]}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay >= 60 min -> INR 100, delay >= 30 min -> INR 50, otherwise INR 0."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Build the order's features with the Part A/B code, score it with models/model_v2.pkl and compare
    the probability with RISK_THRESHOLD."""
    from src.features import build_features
    from src.predict import RISK_THRESHOLD, load_model
    from src.train import model_inputs
    row, error = _find_order(order_id)
    if error:
        return {"error": error}
    feats = build_features(row.to_frame().T.infer_objects())
    segments = pd.read_csv(SEGMENTS_FILE)
    feats["segment"] = feats["customer_id"].map(dict(zip(segments["customer_id"], segments["segment"])))
    bundle = load_model("v2")
    prob = float(bundle["model"].predict_proba(model_inputs(feats)[bundle["columns"]])[:, 1][0])
    return {"order_id": order_id, "refund_risk": round(prob, 4), "threshold": RISK_THRESHOLD,
            "high_risk": prob >= RISK_THRESHOLD}


def search_policy(query):
    """Retrieve the top-3 policy sections for a question (Part D retrieval)."""
    from src.rag import retrieve
    return {"query": query, "results": [{"policy_id": r["policy_id"], "score": round(r["score"], 4),
                                         "text": r["text"]} for r in retrieve(query, k=3)]}


if __name__ == "__main__":
    for oid in ["ORD000266", "ORD000047", "ORD000009", "ORD000001", "ORD000002", "ORD999999", "ORD00026"]:
        print(oid, check_delay_compensation(oid))
    print(get_order_details("ORD000266"))
    print(predict_refund_risk("ORD000266"))
    print([r["policy_id"] for r in search_policy("How long does a card refund take?")["results"]])