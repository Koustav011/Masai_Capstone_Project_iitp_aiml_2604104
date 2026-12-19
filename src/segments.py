"""Part B task 1: group customers with K-Means and attach a segment to every order."""
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_COLUMNS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
CHOSEN_K = 3


def customer_table(orders):
    """One row per customer with the three segmentation columns."""
    return orders.groupby("customer_id")[SEGMENT_COLUMNS].first().reset_index()


def compare_k(scaled, k_values=range(2, 7)):
    """Inertia and silhouette score for each K."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=20).fit(scaled)
        rows.append({"K": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(scaled, km.labels_)})
    return pd.DataFrame(rows).set_index("K")


def name_segments(profile):
    """Give each cluster a business name from its profile."""
    names = {}
    names[profile["customer_tenure_days"].idxmin()] = "New occasional buyers"
    names[profile["orders_last_90d"].idxmax()] = "Frequent regulars"
    names[profile["avg_order_value_inr"].idxmax()] = "High basket buyers"
    return names


def build_segments(features_path="data/processed/orders_features.csv"):
    """Fit the segmenter, save every output and return the tables for the report."""
    orders = pd.read_csv(features_path)
    customers = customer_table(orders)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customers[SEGMENT_COLUMNS])
    k_table = compare_k(scaled)

    kmeans = KMeans(n_clusters=CHOSEN_K, random_state=42, n_init=20).fit(scaled)
    customers["cluster"] = kmeans.labels_
    profile = customers.groupby("cluster")[SEGMENT_COLUMNS].mean()
    names = name_segments(profile)
    customers["segment"] = customers["cluster"].map(names)

    mapping = customers[["customer_id", "segment"]]
    mapping.to_csv("data/processed/customer_segments.csv", index=False)
    model_table = orders.merge(mapping, on="customer_id", how="left", validate="many_to_one")
    assert len(model_table) == 4000 and model_table["segment"].notna().all()
    model_table.to_csv("data/processed/orders_model.csv", index=False)
    joblib.dump({"scaler": scaler, "kmeans": kmeans, "columns": SEGMENT_COLUMNS,
                 "names": names}, "models/segmenter.pkl")

    seg_profile = customers.groupby("segment").agg(
        customers=("customer_id", "count"),
        **{f"mean_{c}": (c, "mean") for c in SEGMENT_COLUMNS})
    rates = model_table.groupby("segment")["refund_requested"].agg(orders="count", refunds="sum")
    seg_profile = seg_profile.join(rates)
    seg_profile["refund_rate_pct"] = 100 * seg_profile["refunds"] / seg_profile["orders"]
    return k_table, seg_profile


if __name__ == "__main__":
    k_table, seg_profile = build_segments()
    print(k_table.round(4))
    print(seg_profile.round(3).to_string())