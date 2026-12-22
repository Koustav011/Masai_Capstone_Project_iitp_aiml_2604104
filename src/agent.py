"""Part E: the care agent. Perceive -> Reason -> Act -> Observe, with tools, memory and the mock LLM."""
import re

from src.llm import build_prompt, mock_llm
from src.memory import Memory
from src.rag import MIN_SCORE
from src.text import classify_ticket
from src.tools import (ORDER_ID_RE, check_delay_compensation, get_order_details, predict_refund_risk,
                       search_policy)

# A digit must follow ORD, so the ordinary word "ORDER" is not read as a broken order ID.
ORDER_TOKEN_RE = re.compile(r"\bORD\d[0-9A-Za-z]*\b")
# Whole words only, so "credited" or "latest" does not count as a message about lateness.
LATE_RE = re.compile(r"\b(late|delay|delayed|compensation|waiting)\b", flags=re.I)
FACTS_WORDS = ("what is my name", "what's my name", "which order")
RECALL_WORDS = ("what did i ask", "what did i say", "my earlier question", "my previous question")
# Words that only greet or introduce. If nothing else is left, the message is just a greeting.
GREETING_RE = re.compile(r"(?i:\b(?:hi|hello|hey|there)\b)|\b(?:I am|My name is|my name is|from)\s+[A-Z][a-z]+")

# The rule table (documented in docs/agent_report.md). Checked from top to bottom.
RULES = [
    ("R1", "empty or whitespace-only message", "refuse politely, no tool"),
    ("R2", "a token starting with ORD and a digit that is not ORD + 6 digits", "refuse politely, no tool"),
    ("R3", "a well-formed order ID in the message, whatever the class or other words",
     "get_order_details; if not found refuse, else check_delay_compensation + predict_refund_risk"),
    ("R4", "asks for their name, their order or an earlier question (memory phrases)",
     "answer from the key facts or vector memory, no tool; say so politely if there is nothing to recall"),
    ("R5", "no order ID, but one is remembered and the message is about lateness or compensation "
           "(late words, or class late_delivery without the word refund)", "same tools as R3, on the remembered order"),
    ("R6", "only a greeting or introduction", "greet from the key facts, no tool"),
    ("R7", "anything else (a policy question)", "search_policy; refuse if top-1 score < MIN_SCORE"),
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


def use_order_tools(trace, rule, order_id):
    """Look the order up and, if it exists, apply P01 and score its risk. Returns (context chunk, refusal)."""
    details = step(trace, f"{rule}: order {order_id} is involved, so look it up first.",
                   "get_order_details", order_id, get_order_details(order_id))
    if "error" in details:
        return None, polite_refusal(details["error"])
    comp = step(trace, f"{rule}: the order exists, so apply policy P01 to its delay.",
                "check_delay_compensation", order_id, check_delay_compensation(order_id))
    risk = step(trace, f"{rule}: score the refund risk so a person can review risky orders.",
                "predict_refund_risk", order_id, predict_refund_risk(order_id))
    return order_chunk(details, comp, risk), None


def facts_text(session):
    """One sentence with the key facts, saying plainly which ones are not known yet."""
    name, city, order = (session.fact(k, None) for k in ("name", "city", "last_order_id"))
    who = f"Your name is {name}" + (f" from {city}" if city else "") if name else "You have not told me your name yet"
    which = f"the order you complained about is {order}" if order else "you have not mentioned an order yet"
    return f"{who}, and {which}."


def run_agent(message, session=None):
    """Run one turn. Returns answer, trace, perceived input, tools called, buffer tokens, dropped and recalled."""
    session = Memory() if session is None else session
    trace, chunks, recalled = [], [], []
    text = "" if message is None else str(message)

    # ---------------- Perceive
    tokens = ORDER_TOKEN_RE.findall(text)
    perceived = {"text": text, "order_ids": tokens,
                 "category": classify_ticket(text)[0] if text.strip() else None}
    previous_order = session.fact("last_order_id", None)
    if text.strip():
        turn = session.add_user(text)
    lower = text.lower()
    about_lateness = bool(LATE_RE.search(text)) or (perceived["category"] == "late_delivery" and "refund" not in lower)

    # ---------------- Reason, Act, Observe
    answer = None
    if not text.strip():                                                        # R1
        step(trace, "R1: the message is empty, so there is nothing to act on.", "none", None, "refused")
        answer = polite_refusal("your message was empty.")
    elif any(not ORDER_ID_RE.match(t) for t in tokens):                         # R2
        bad = next(t for t in tokens if not ORDER_ID_RE.match(t))
        step(trace, f"R2: '{bad}' is not ORD followed by six digits, so no tool is called.", "none", bad, "refused")
        answer = polite_refusal(f"'{bad}' is not a valid order ID (it should look like ORD000123).")
    elif tokens:                                                                # R3
        chunk, answer = use_order_tools(trace, "R3", tokens[0])
        if chunk:
            chunks.append(chunk)
        elif previous_order:        # the lookup failed: keep the last real order as the remembered one
            session.facts["last_order_id"] = previous_order
        else:
            session.facts.pop("last_order_id", None)
    elif any(w in lower for w in RECALL_WORDS):                                 # R4, earlier question
        recalled = session.recall(text, k=2, before_turn=turn)
        step(trace, "R4: the customer asks about an earlier question, so recall similar past turns.",
             "memory.recall", text, recalled)
        if recalled:
            best = recalled[0]
            chunks.append({"id": "MEMORY", "text": f"In turn {best['turn']} you asked: \"{best['text']}\" "
                                                   f"(similarity {best['score']:.3f})."})
        else:
            answer = "You have not asked me anything earlier in this chat. What would you like to know?"
    elif any(w in lower for w in FACTS_WORDS):                                  # R4, own details
        step(trace, "R4: the customer asks about their own details, so read the key facts.",
             "memory.facts", None, dict(session.facts))
        chunks.append({"id": "MEMORY", "text": facts_text(session)})
    elif previous_order and about_lateness:                                     # R5
        chunk, answer = use_order_tools(trace, "R5", previous_order)
        if chunk:
            chunks.append(chunk)
    elif not re.search(r"\w", GREETING_RE.sub(" ", text)):                      # R6
        step(trace, "R6: only a greeting, so greet from the key facts.", "none", None, "greeting")
        chunks.append({"id": "MEMORY", "text": f"Hello {session.fact('name', 'there')}, how can I help with "
                                               "your order today?"})
    else:                                                                       # R7
        found = step(trace, "R7: a policy question, so search the care handbook.", "search_policy", text,
                     search_policy(text))
        if found["results"][0]["score"] >= MIN_SCORE:
            chunks += [{"id": r["policy_id"], "text": r["text"]} for r in found["results"]]

    if answer is None:
        if chunks:   # the main chunk stays first; key facts and recalled turns follow it in the Context
            recalled = recalled or session.recall(text, k=2, before_turn=turn)
            chunks.append({"id": "MEMORY", "text": f"Key facts: {session.facts}"})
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
