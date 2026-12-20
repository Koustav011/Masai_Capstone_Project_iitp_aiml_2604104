"""Part E: the care agent. Perceive -> Reason -> Act -> Observe, with tools, memory and the mock LLM."""
import re

from src.llm import build_prompt, mock_llm
from src.memory import Memory
from src.rag import MIN_SCORE
from src.text import classify_ticket
from src.tools import (ORDER_ID_RE, check_delay_compensation, get_order_details, predict_refund_risk,
                       search_policy)

ORDER_TOKEN_RE = re.compile(r"\bORD[0-9A-Za-z]*\b")
LATE_WORDS = ("late", "delay", "compensation", "credit", "wait")
FACTS_WORDS = ("remind me", "my name", "which order")
RECALL_WORDS = ("what did i ask", "earlier", "before")
GREETING_RE = re.compile(r"^\s*(hi|hello|hey)\b", flags=re.I)

# The rule table (documented in docs/agent_report.md). Checked from top to bottom.
RULES = [
    ("R1", "empty or whitespace-only message", "refuse politely, no tool"),
    ("R2", "an ORD... token that is not ORD + 6 digits", "refuse politely, no tool"),
    ("R3", "asks about name, order or earlier questions (memory words)", "answer from memory, no tool"),
    ("R4", "well-formed order ID in the message, or a remembered one when the message is about lateness "
           "or compensation (late words or class late_delivery)",
     "get_order_details; if not found refuse, else check_delay_compensation + predict_refund_risk"),
    ("R5", "greeting with no question", "greet from key facts, no tool"),
    ("R6", "anything else (a policy question)", "search_policy; refuse if top-1 score < MIN_SCORE"),
]


def polite_refusal(reason):
    return f"Sorry, I can't help with that yet: {reason} Please check and send it again."


def step(trace, thought, action, action_input, observation):
    trace.append({"thought": thought, "action": action, "action_input": action_input,
                  "observation": observation})
    return observation


def order_chunk(details, comp, risk):
    """Turn the tool results into one context chunk tagged with the policy that decides the credit."""
    delay = comp["delay_min"]
    if comp["compensation_inr"] > 0:
        credit = (f"Under policy P01 this earns a wallet credit of INR {comp['compensation_inr']}, "
                  "added automatically within 24 hours.")
    else:
        credit = "That is under the 30 minutes policy P01 needs, so no delay credit applies (INR 0)."
    review = " Its refund risk is high, so a care executive will review it." if risk.get("high_risk") else ""
    text = (f"Order {details['order_id']} was promised in {details['promised_eta_min']} minutes and arrived in "
            f"{details['actual_delivery_min']}, a delay of {delay} minutes. {credit}{review}")
    return {"id": "P01", "text": text}


def run_agent(message, session=None):
    """Run one turn. Returns answer, trace, perceived input, tools called, buffer tokens, dropped and recalled."""
    session = Memory() if session is None else session
    trace, chunks, recalled = [], [], []
    text = "" if message is None else str(message)

    # ---------------- Perceive
    tokens = ORDER_TOKEN_RE.findall(text)
    perceived = {"text": text, "order_ids": tokens,
                 "category": classify_ticket(text)[0] if text.strip() else None}
    if text.strip():
        turn = session.add_user(text)
    lower = text.lower()

    # ---------------- Reason, Act, Observe
    answer = None
    if not text.strip():                                                        # R1
        step(trace, "R1: the message is empty, so there is nothing to act on.", "none", None, "refused")
        answer = polite_refusal("your message was empty.")
    elif any(not ORDER_ID_RE.match(t) for t in tokens):                         # R2
        bad = next(t for t in tokens if not ORDER_ID_RE.match(t))
        step(trace, f"R2: '{bad}' is not ORD followed by six digits, so no tool is called.", "none", bad, "refused")
        answer = polite_refusal(f"'{bad}' is not a valid order ID (it should look like ORD000123).")
    elif any(w in lower for w in FACTS_WORDS + RECALL_WORDS):                   # R3
        if any(w in lower for w in RECALL_WORDS):
            recalled = session.recall(text, k=2, before_turn=turn)
            best = recalled[0]
            step(trace, "R3: the customer asks about an earlier question, so recall similar past turns.",
                 "memory.recall", text, recalled)
            chunks.append({"id": "MEMORY", "text": f"In turn {best['turn']} you asked: \"{best['text']}\" "
                                                   f"(similarity {best['score']:.3f})."})
        else:
            facts = {k: session.fact(k) for k in ("name", "city", "last_order_id")}
            step(trace, "R3: the customer asks about their own details, so read the key facts.",
                 "memory.facts", None, facts)
            chunks.append({"id": "MEMORY", "text": f"Your name is {facts['name']} from {facts['city']}, and the "
                                                   f"order you complained about is {facts['last_order_id']}."})
    else:
        order_id = tokens[0] if tokens else None
        if order_id is None and (any(w in lower for w in LATE_WORDS) or perceived["category"] == "late_delivery"):
            order_id = session.fact("last_order_id", None)
        if order_id:                                                            # R4
            details = step(trace, f"R4: order {order_id} is involved, so look it up first.",
                           "get_order_details", order_id, get_order_details(order_id))
            if "error" in details:
                answer = polite_refusal(details["error"])
            else:
                comp = step(trace, "R4: the order exists, so apply policy P01 to its delay.",
                            "check_delay_compensation", order_id, check_delay_compensation(order_id))
                risk = step(trace, "R4: score the refund risk so a person can review risky orders.",
                            "predict_refund_risk", order_id, predict_refund_risk(order_id))
                chunks.append(order_chunk(details, comp, risk))
        elif GREETING_RE.match(text) and "?" not in text:                       # R5
            step(trace, "R5: a greeting with no question, so greet from the key facts.", "none", None, "greeting")
            chunks.append({"id": "MEMORY", "text": f"Hello {session.fact('name', 'there')}, how can I help with "
                                                   "your order today?"})
        else:                                                                   # R6
            found = step(trace, "R6: a policy question, so search the care handbook.", "search_policy", text,
                         search_policy(text))
            if found["results"][0]["score"] >= MIN_SCORE:
                chunks += [{"id": r["policy_id"], "text": r["text"]} for r in found["results"]]

    if answer is None:
        if chunks:   # key facts and recalled turns follow the main chunk in the Context
            chunks.append({"id": "MEMORY", "text": f"Key facts: {session.facts}"})
            if recalled:
                chunks += [{"id": "MEMORY", "text": f"Turn {r['turn']}: {r['text']}"} for r in recalled]
        view, _, _ = session.history_for_prompt()
        history = [(t["role"], t["text"]) for t in view]
        answer = mock_llm(build_prompt(text, chunks, history))
        step(trace, "Observe: build the prompt from the tool results and memory and ask the mock LLM.",
             "mock_llm", text, answer)

    if text.strip():
        session.add_ai(answer)
    _, tokens_used, dropped = session.history_for_prompt()
    return {"answer": answer, "trace": trace, "perceived": perceived,
            "tools": [t["action"] for t in trace if t["action"] not in ("none", "mock_llm")],
            "buffer_tokens": tokens_used, "dropped": dropped, "recalled": recalled}


if __name__ == "__main__":
    for msg in ["", "Where is ORD00026?", "ORD999999 never reached me", "How long does a card refund take?",
                "ORD000266 was delivered so late, what do I get?"]:
        out = run_agent(msg)
        print(repr(msg), "->", out["tools"])
        print("   ", out["answer"])
    print(out["trace"][0])