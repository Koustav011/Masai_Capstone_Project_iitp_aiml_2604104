"""Part A: read the raw files and audit the orders table."""
import pandas as pd


def read_orders(path="data/raw/orders.csv"):
    """Read the raw orders CSV into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path="data/raw/tickets.csv"):
    """Read the raw tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Describe the raw orders before any cleaning."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def to_markdown_table(table):
    """Turn a Series or DataFrame into a Markdown table (no extra library)."""
    if isinstance(table, pd.Series):
        table = table.to_frame()
    table = table.round(3)
    header = "| | " + " | ".join(str(c) for c in table.columns) + " |"
    line = "|---" * (len(table.columns) + 1) + "|"
    rows = ["| " + str(i) + " | " + " | ".join(str(v) for v in row) + " |"
            for i, row in zip(table.index, table.values)]
    return "\n".join([header, line] + rows)


def iqr_fences(series):
    """Return the lower and upper 1.5 x IQR fences of a numeric column."""
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df):
    """Remove exact duplicates, parse dates, fill gaps and flag high-value orders."""
    out = df.drop_duplicates(keep="first").copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")
    out["restaurant_rating"] = out["restaurant_rating"].fillna(out["restaurant_rating"].median())
    out["customer_age"] = out["customer_age"].fillna(out["customer_age"].median())
    low, high = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < low) | (out["order_value_inr"] > high)
    out = out.reset_index(drop=True)
    assert len(out) == 4000, "expected 4,000 unique orders"
    assert out["order_id"].is_unique, "duplicate order_id found"
    assert out.isna().sum().sum() == 0, "missing values remain"
    return out


def save_clean_orders(path="data/processed/orders_clean.csv"):
    """Clean the raw orders and save them for the next steps."""
    clean = clean_orders(read_orders())
    clean.to_csv(path, index=False)
    print("Wrote", path, clean.shape, "high-value flags:", int(clean["is_high_value_order"].sum()))
    return clean


if __name__ == "__main__":
    save_clean_orders()