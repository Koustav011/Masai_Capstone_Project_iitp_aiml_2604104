"""Write the Markdown reports in docs/."""
from src.data import read_orders, audit_orders, to_markdown_table


def write_data_audit(path="docs/data_audit.md"):
    """Audit the raw orders and save the results as Markdown tables."""
    raw = read_orders()
    a = audit_orders(raw)
    rows, cols = a["shape"]
    lines = [
        "# Data audit",
        "",
        "Command: `python -m src.reports`",
        "",
        "## Raw orders (data/raw/orders.csv, before any cleaning)",
        "",
        f"- Shape: {rows} rows x {cols} columns",
        f"- Fully duplicated rows: {a['duplicate_rows']}",
        f"- Distinct order_id values: {raw['order_id'].nunique()}",
        f"- Distinct customers: {raw['customer_id'].nunique()}",
        "",
        "### Column types and missing values",
        "",
        to_markdown_table(a["dtypes"].to_frame("dtype").join(a["missing"].rename("missing"))),
        "",
        "### Numeric summary (df.describe())",
        "",
        to_markdown_table(a["describe"].T),
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote", path)


if __name__ == "__main__":
    write_data_audit()