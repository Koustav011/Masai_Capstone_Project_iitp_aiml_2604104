"""Part F tasks 2 and 3: call the running API and write docs/api_log.md (run the server first)."""
import json
import time
import urllib.error
import urllib.request

import pandas as pd

BASE = "http://127.0.0.1:8000"
START_COMMAND = r".venv\Scripts\python.exe -m uvicorn app:app --port 8000"


def call(method, path, payload=None):
    """Send one request and return (status, response JSON, milliseconds)."""
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req) as resp:
            status, body = resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        status, body = err.code, json.loads(err.read())
    return status, body, (time.perf_counter() - start) * 1000


def requests_to_log():
    orders = pd.read_csv("data/processed/orders_clean.csv").drop(columns="refund_requested")   # never send the target
    session = f"demo-{int(time.time())}"        # a new session each run, so old turns are not remembered
    order1 = json.loads(orders.iloc[0].to_json())
    order2 = json.loads(orders[orders["order_id"] == "ORD000266"].iloc[0].to_json())
    bad_order = dict(order1, items_count=0, order_id="ORD12", weather="Snow")
    return [
        ("GET", "/health", None),
        ("POST", "/predict-risk", order1),
        ("POST", "/predict-risk", order2),
        ("POST", "/predict-risk", bad_order),
        ("POST", "/triage", {"text": "my order has not arrived and it is late"}),
        ("POST", "/triage", {"text": "money was deducted but the payment failed"}),
        ("POST", "/triage", {"text": "   "}),
        ("POST", "/ask", {"message": "Hi, I am Aarav from Pune.", "session_id": session}),
        ("POST", "/ask", {"message": "My order ORD000266 was very late.", "session_id": session}),
        ("POST", "/ask", {"session_id": session}),
    ]


def timing_table():
    """Average of 100 predict_one calls, one predict_batch over all orders, and a check that both agree."""
    from src.predict import predict_batch, predict_one
    orders = pd.read_csv("data/processed/orders_clean.csv")
    start = time.perf_counter()
    batch = predict_batch()
    batch_ms = (time.perf_counter() - start) * 1000
    saved = pd.read_csv("data/processed/batch_predictions.csv")
    times, diffs = [], []
    for i, row in orders.head(100).iterrows():
        start = time.perf_counter()
        one = predict_one(row.to_dict())
        times.append((time.perf_counter() - start) * 1000)
        diffs.append(abs(one["refund_risk"] - batch.loc[i, "refund_risk"]))
    csv_diff = (saved["refund_risk"] - batch["refund_risk"]).abs().max()
    one_ms = sum(times) / len(times)
    return ["| mode | orders | total time (ms) | time per order (ms) |", "|---|---|---|---|",
            f"| predict_one (real-time), average of 100 calls | 100 | {sum(times):.1f} | {one_ms:.3f} |",
            f"| predict_batch (batch), one call | {len(batch)} | {batch_ms:.1f} | {batch_ms / len(batch):.4f} |", "",
            f"Largest difference between predict_one and predict_batch over these 100 orders, in memory: {max(diffs):.1e} "
            f"(limit 1e-9). Largest difference after saving to CSV and reading back: {csv_diff:.1e} (limit 1e-6)."]


def write_api_log(path="docs/api_log.md"):
    lines = ["# API log (Part F)", "", "Server started from the repository root with:", "", "```", START_COMMAND, "```",
             "", "Each request below was sent to the running server by `python -m src.api_log`; the time is the "
             "full round trip measured by the client.", ""]
    triage_ms = []
    for method, path_, payload in requests_to_log():
        status, body, ms = call(method, path_, payload)
        if path_ == "/triage" and status == 200:
            triage_ms.append(ms)
        lines += [f"### {method} {path_} -> {status} ({ms:.1f} ms)", "", "Request:", "", "```json",
                  json.dumps(payload, indent=2) if payload is not None else "(no body)", "```", "",
                  "Response:", "", "```json", json.dumps(body, indent=2), "```", ""]
    lines += ["## Batch versus real-time", ""] + timing_table() + [
        "",
        "- Batch suits work that can wait: a nightly list of high-risk orders for the care team to check first.",
        "- Real-time suits a waiting customer: a chat message on /ask, routing on /triage, one order on /predict-risk.",
        "- Batch is far cheaper per order because the model, segments and features are loaded once for the whole file.",
        f"- Real-time pays that cost on every call. The first /triage call took {triage_ms[0] / 1000:.1f} s because it "
        f"loads the embedding model; the next took {triage_ms[1]:.0f} ms, so warm the server up before customers use it.",
        ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote", path)


if __name__ == "__main__":
    write_api_log()
