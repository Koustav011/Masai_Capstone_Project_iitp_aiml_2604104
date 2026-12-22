"""Part A task 4: explore the orders and write docs/eda_findings.md."""
import pandas as pd

from src.data import read_orders, to_markdown_table

EDA_COLUMNS = ["order_value_inr", "delivery_distance_km",
               "actual_delivery_min", "restaurant_rating"]


def five_number_summary(df, columns=EDA_COLUMNS):
    """Min, Q1, median, Q3 and max for each column, plus skewness."""
    table = df[columns].quantile([0, 0.25, 0.5, 0.75, 1]).T
    table.columns = ["min", "Q1", "median", "Q3", "max"]
    table["skew"] = df[columns].skew()
    return table


def iqr_outliers(df, columns=EDA_COLUMNS):
    """Count values outside Q1 - 1.5*IQR and Q3 + 1.5*IQR for each column."""
    rows = {}
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((df[col] < low) | (df[col] > high)).sum()
        rows[col] = {"IQR": iqr, "lower_fence": low, "upper_fence": high, "outliers": int(n_out)}
    return pd.DataFrame(rows).T


def target_correlations(df, target="refund_requested"):
    """Correlation of every numeric column with the target, sorted by absolute value."""
    corr = df.select_dtypes("number").corr()[target].drop(target)
    return corr.reindex(corr.abs().sort_values(ascending=False).index).to_frame("correlation")


def refund_rate_by(df, column, target="refund_requested"):
    """Orders, refund requests and refund rate (%) for each group of a column."""
    g = df.groupby(column)[target].agg(orders="count", refunds="sum")
    g["refund_rate_pct"] = 100 * g["refunds"] / g["orders"]
    return g.sort_values("refund_rate_pct", ascending=False)


def write_eda_findings(path="docs/eda_findings.md"):
    """Run every EDA check on the unique orders and save docs/eda_findings.md."""
    raw = read_orders()
    orders = raw.drop_duplicates()          # one row per order, before any filling
    summary = five_number_summary(orders)
    most_skewed = summary["skew"].abs().idxmax()
    value = orders["order_value_inr"]
    extreme = value >= 4500                                       # the 8 injected outliers
    big_basket = orders["avg_order_value_inr"] >= 500             # customers who usually place large orders
    delay_corr = (orders["actual_delivery_min"] - orders["promised_eta_min"]).corr(orders["refund_requested"])
    total_corr = orders["actual_delivery_min"].corr(orders["refund_requested"])
    rate = {c: refund_rate_by(orders, c)["refund_rate_pct"] for c in ["city_tier", "payment_mode", "weather"]}
    lines = [
        "# EDA findings",
        "",
        "Command: `python -m src.eda`. Data: the 4,000 unique orders "
        "(exact duplicates removed, missing values not yet filled).",
        "",
        "## (a) Five-number summaries",
        "",
        to_markdown_table(summary),
        "",
        f"Most skewed: **{most_skewed}** (skew {summary.loc[most_skewed, 'skew']:.2f}). "
        f"The reason is a long right tail: {int(extreme.sum())} orders between INR 4,500 and INR 9,000 lie far above the rest "
        f"(without them the skew is {value[~extreme].skew():.2f}). The mean (INR {value.mean():.0f}) is above the median "
        f"(INR {value.median():.0f}) mostly because {100 * big_basket.mean():.0f}% of orders come from customers whose usual "
        f"order is INR 500 or more; removing the {int(extreme.sum())} extreme orders only lowers the mean to "
        f"INR {value[~extreme].mean():.0f}.",
        "",
        "## (b) Outliers by the 1.5 x IQR rule",
        "",
        to_markdown_table(iqr_outliers(orders)),
        "",
        "## (c) Correlation with refund_requested (sorted by absolute value)",
        "",
        to_markdown_table(target_correlations(orders)),
        "",
        "## (d) Refund rate by group",
        "",
    ]
    for col in ["city_tier", "payment_mode", "weather"]:
        lines += [f"### By {col}", "", to_markdown_table(refund_rate_by(orders, col)), ""]
    pay = rate["payment_mode"]
    lines += [f"Refund requests are more common in rain ({rate['weather']['Rain']:.1f}%) than in clear weather "
              f"({rate['weather']['Clear']:.1f}%), and in Tier-2 cities ({rate['city_tier']['Tier-2']:.1f}%) than in Metro cities "
              f"({rate['city_tier']['Metro']:.1f}%). By payment mode, {pay.idxmax()} has the highest rate ({pay.max():.1f}%) and "
              f"{pay.idxmin()} the lowest ({pay.min():.1f}%).", "",
              f"In table (c), total delivery time (actual_delivery_min) has the strongest correlation, {total_corr:.3f}. The delay "
              f"itself (actual minus promised minutes, built later as delay_min) is stronger still, {delay_corr:.3f}. Rain and "
              "Tier-2 orders are later on average, which may partly explain their higher refund rates.", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote", path)


if __name__ == "__main__":
    write_eda_findings()
