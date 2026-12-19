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