r"""Part F: the Swiggy Care Copilot API.

Start it from the repository root with:
    .venv\Scripts\python.exe -m uvicorn app:app --port 8000
"""
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot")
SESSIONS = {}           # one Memory per session_id


class Order(BaseModel):
    """The cleaned-order fields predict_one needs."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str
    order_date: str
    order_hour: int = Field(ge=0, le=23)
    city: str
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["Card", "Cash on Delivery", "UPI", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(gt=0)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(gt=0)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: bool = False


class Ticket(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)     # so "   " counts as empty and is rejected
    text: str = Field(min_length=1)


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": "v2", "model": load_model("v2").get("name", "v2"),
            "risk_threshold": RISK_THRESHOLD}


@app.post("/predict-risk")
def predict_risk(order: Order):
    try:
        result = predict_one(order.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"order_id": result["order_id"], "refund_risk": result["refund_risk"],
            "risk_threshold": result["threshold"], "high_risk": result["high_risk"]}


@app.post("/triage")
def triage(ticket: Ticket):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(question: Question):
    session = SESSIONS.setdefault(question.session_id, Memory())
    out = run_agent(question.message, session)
    return {"session_id": question.session_id, "answer": out["answer"], "tools": out["tools"],
            "trace": [{k: str(v) for k, v in t.items()} for t in out["trace"]]}
