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
