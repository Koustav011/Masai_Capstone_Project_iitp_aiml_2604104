"""Part A task 6: build model features from the cleaned orders."""
import numpy as np
import pandas as pd

# Fixed category lists, so a single order gets the same columns as the full table.
CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_EDGES = [0, 2, 5, 8, np.inf]
DISTANCE_LABELS = ["short", "local", "medium", "long"]


def build_features(df):
    """Return a new table of model features; works with or without refund_requested."""
    out = df.copy()
    dates = pd.to_datetime(out["order_date"])
    out["order_month"] = dates.dt.month
    out["order_dayofweek"] = dates.dt.dayofweek          # Monday = 0, Sunday = 6
    out["is_weekend"] = out["order_dayofweek"] >= 5

    if (out["items_count"] <= 0).any() or (out["promised_eta_min"] <= 0).any():
        raise ValueError("items_count and promised_eta_min must be positive")
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    # Bands are [0, 2), [2, 5), [5, 8), [8, infinity): the left edge is included.
    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, right=False).astype(str)
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_ORDER)

    for col, cats in CATEGORIES.items():
        for cat in cats:
            out[f"{col}_{cat}"] = (out[col] == cat).astype(int)

    # Original text columns are kept for reports and fairness checks in Part B.
    if not out["distance_band"].isin(DISTANCE_LABELS).all():
        raise ValueError("a distance fell outside every band")
    if out["membership_level_code"].isna().any():
        raise ValueError("unknown membership level")
    return out


def save_features(path="data/processed/orders_features.csv"):
    """Build features from orders_clean.csv and save them."""
    clean = pd.read_csv("data/processed/orders_clean.csv")
    feats = build_features(clean)
    feats.to_csv(path, index=False)
    print("Wrote", path, feats.shape)
    print(feats["distance_band"].value_counts().to_dict())
    return feats


if __name__ == "__main__":
    save_features()