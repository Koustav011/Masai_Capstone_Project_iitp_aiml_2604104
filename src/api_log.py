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
    orders = pd.read_csv("data/processed/orders_clean.csv")
    order1 = json.loads(orders.iloc[0].to_json())
    order2 = json.loads(orders[orders["order_id"] == "ORD000266"].iloc[0].to_json())
    bad_order = dict(order1, items_count=0, order_id="ORD12")
    return [
        ("GET", "/health", None),
        ("POST", "/predict-risk", order1),
        ("POST", "/predict-risk", order2),
        ("POST", "/predict-risk", bad_order),
        ("POST", "/triage", {"text": "my order has not arrived and it is late"}),
        ("POST", "/triage", {"text": "money was deducted but the payment failed"}),
        ("POST", "/triage", {"text": ""}),
        ("POST", "/ask", {"message": "Hi, I am Aarav from Pune.", "session_id": "demo"}),
        ("POST", "/ask", {"message": "My order ORD000266 was very late.", "session_id": "demo"}),
        ("POST", "/ask", {"session_id": "demo"}),
    ]


def timing_table():
    """Average of 100 predict_one calls and one predict_batch over all orders."""
    from src.predict import predict_batch, predict_one
    orders = pd.read_csv("data/processed/orders_clean.csv")
    start = time.perf_counter()
    batch = predict_batch()
    batch_ms = (time.perf_counter() - start) * 1000
    times = []
    for _, row in orders.head(100).iterrows():
        start = time.perf_counter()
        predict_one(row.to_dict())
        times.append((time.perf_counter() - start) * 1000)
    one_ms = sum(times) / len(times)
    return ["| mode | orders | total time (ms) | time per order (ms) |", "|---|---|---|---|",
            f"| predict_one (real-time), average of 100 calls | 100 | {sum(times):.1f} | {one_ms:.3f} |",
            f"| predict_batch (batch), one call | {len(batch)} | {batch_ms:.1f} | {batch_ms / len(batch):.4f} |"]


def write_api_log(path="docs/api_log.md"):
    lines = ["# API log (Part F)", "", "Server started from the repository root with:", "", "```", START_COMMAND, "```",
             "", "Each request below was sent to the running server by `python -m src.api_log`; the time is the "
             "full round trip measured by the client.", ""]
    for method, path_, payload in requests_to_log():
        status, body, ms = call(method, path_, payload)
        if path_ == "/ask" and status == 200:
            body = {k: body[k] for k in ("session_id", "answer", "tools")} | {"trace": body["trace"][:2]}
        lines += [f"### {method} {path_} -> {status} ({ms:.1f} ms)", "", "Request:", "", "```json",
                  json.dumps(payload, indent=2) if payload is not None else "(no body)", "```", "",
                  "Response:", "", "```json", json.dumps(body, indent=2), "```", ""]
    lines += ["## Batch versus real-time", ""] + timing_table() + [
        "",
        "Batch suits work that can wait and covers many orders at once: for example a nightly list of yesterday's "
        "high-risk orders for the care team to check before customers complain, or a weekly refund-risk report. "
        "Real-time suits a customer who is waiting: a live chat message on /ask, ticket routing on /triage, or "
        "scoring one order the moment a complaint arrives on /predict-risk. Batch is far cheaper per order because "
        "the model and features load once, while real-time pays that cost on every call but answers in well under "
        "a second.", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote", path)


if __name__ == "__main__":
    write_api_log()