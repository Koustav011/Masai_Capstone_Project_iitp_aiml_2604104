"""Settings and helpers used to score new orders."""
import joblib

RISK_THRESHOLD = 0.2


def load_model(version="v2"):
    """Load models/model_v1.pkl or models/model_v2.pkl (a dict with the model and its input columns)."""
    return joblib.load(f"models/model_{version}.pkl")


def refund_risk(orders, version="v2"):
    """Refund probability for each row of a model-ready orders table, plus a risky flag."""
    bundle = load_model(version)
    prob = bundle["model"].predict_proba(orders[bundle["columns"]])[:, 1]
    return prob, (prob >= RISK_THRESHOLD).astype(int)


# ---------------------------------------------------------------- F3 real-time and batch prediction
def prepare_orders(clean_orders):
    """Cleaned orders -> model-ready rows: Part A features plus the Part B segment looked up from customer_segments.csv."""
    import pandas as pd
    from src.features import build_features
    feats = build_features(pd.DataFrame(clean_orders))
    segments = pd.read_csv("data/processed/customer_segments.csv")
    feats["segment"] = feats["customer_id"].map(dict(zip(segments["customer_id"], segments["segment"])))
    unknown = feats.loc[feats["segment"].isna(), "customer_id"].tolist()
    if unknown:
        raise ValueError(f"Unknown customer_id, no saved segment: {unknown[:5]}")
    return feats

def score(clean_orders, version="v2"):
    """Refund probabilities and flags for a table of cleaned orders."""
    from src.train import model_inputs
    bundle = load_model(version)
    X = model_inputs(prepare_orders(clean_orders))[bundle["columns"]]
    prob = bundle["model"].predict_proba(X)[:, 1]
    return prob, prob >= RISK_THRESHOLD


def predict_one(order_dict, version="v2"):
    """Real-time: one cleaned order as a dict -> probability, threshold and flag, straight away."""
    prob, flag = score([order_dict], version)
    return {"order_id": order_dict.get("order_id"), "refund_risk": float(prob[0]),
            "threshold": RISK_THRESHOLD, "high_risk": bool(flag[0])}


def predict_batch(input_csv="data/processed/orders_clean.csv", output_csv="data/processed/batch_predictions.csv",
                  version="v2"):
    """Batch: score a whole file, write order_id, probability and flag to output_csv, return the table."""
    import pandas as pd
    orders = pd.read_csv(input_csv)
    prob, flag = score(orders, version)
    out = pd.DataFrame({"order_id": orders["order_id"], "refund_risk": prob, "high_risk": flag})
    out.to_csv(output_csv, index=False)
    return out


if __name__ == "__main__":
    import time
    import pandas as pd
    orders = pd.read_csv("data/processed/orders_clean.csv")
    start = time.perf_counter()
    batch = predict_batch()
    batch_ms = (time.perf_counter() - start) * 1000
    one_ms, diffs = [], []
    for _, row in orders.head(100).iterrows():
        start = time.perf_counter()
        result = predict_one(row.to_dict())
        one_ms.append((time.perf_counter() - start) * 1000)
        diffs.append(abs(result["refund_risk"] - batch.loc[_, "refund_risk"]))
    print("predict_one: average of 100 calls", round(sum(one_ms) / len(one_ms), 2), "ms per order")
    print("predict_batch:", len(batch), "orders in", round(batch_ms, 1), "ms =",
          round(batch_ms / len(batch), 4), "ms per order")
    print("Largest difference one vs batch over 100 orders:", max(diffs))
    print("Flagged high risk in batch:", int(batch["high_risk"].sum()))