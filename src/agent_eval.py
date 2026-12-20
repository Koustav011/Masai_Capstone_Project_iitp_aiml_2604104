"""Part E tasks 5 and 6: the scripted 12-turn session and the 8 single-message scenarios."""
import pandas as pd

from src.agent import run_agent
from src.memory import Memory

SCRIPT = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, P01"),
    ("Order ORD000047 arrived late", "delay 58, INR 50, P01"),
    ("ORD000009 reached after a long wait", "delay 30, INR 50, P01"),
    ("ORD000001 was a bit late", "delay 29, INR 0"),
    ("ORD000002 was fine, just checking the status", "delay 8, INR 0"),
    ("ORD999999 never reached me", "only get_order_details, then a polite refusal"),
    ("Where is ORD00026?", "malformed ID rejected, no tool called"),
    ("How long does a card refund take?", "search_policy, P02 cited"),
]


def run_script():
    """Run the 12 turns in one session and return one row per turn."""
    session, rows = Memory(), []
    for n, message in enumerate(SCRIPT, 1):
        out = run_agent(message, session)
        rows.append({"turn": n, "user": message, "answer": out["answer"],
                     "tools": ", ".join(out["tools"]) or "none", "buffer_tokens": out["buffer_tokens"],
                     "older_turns_dropped": "yes" if out["dropped"] else "no",
                     "recalled": "; ".join(f"turn {r['turn']} ({r['score']:.3f})" for r in out["recalled"]) or "-"})
    return pd.DataFrame(rows)


def run_scenarios():
    """Run each scenario in a fresh session and check it against the expected result."""
    rows = []
    for n, (message, expected) in enumerate(SCENARIOS, 1):
        out = run_agent(message, Memory())
        comp = next((t["observation"] for t in out["trace"] if t["action"] == "check_delay_compensation"), {})
        if n <= 5:
            want_delay, want_inr = [int(x.split()[-1]) for x in expected.split(", ")[:2]]
            ok = comp.get("delay_min") == want_delay and comp.get("compensation_inr") == want_inr
        elif n == 6:
            ok = out["tools"] == ["get_order_details"] and out["answer"].startswith("Sorry")
        elif n == 7:
            ok = out["tools"] == [] and out["answer"].startswith("Sorry")
        else:
            ok = out["tools"] == ["search_policy"] and out["answer"].endswith("[P02]")
        rows.append({"#": n, "message": message, "tools": ", ".join(out["tools"]) or "none",
                     "delay_min": comp.get("delay_min", "-"), "compensation_inr": comp.get("compensation_inr", "-"),
                     "expected": expected, "matches": "yes" if ok else "NO"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    script = run_script()
    print(script[["turn", "tools", "buffer_tokens", "older_turns_dropped", "recalled"]].to_string(index=False))
    for n in (3, 11, 12):
        print(f"Turn {n} answer:", script.loc[n - 1, "answer"])
    print(run_scenarios()[["#", "tools", "delay_min", "compensation_inr", "matches"]].to_string(index=False))