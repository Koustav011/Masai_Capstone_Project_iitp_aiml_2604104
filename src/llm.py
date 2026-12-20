"""Part D: the prompt builder and a deterministic mock LLM (no network calls)."""
import re

REFUSAL = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT CONTEXT: no policy is relevant enough to answer."
SYSTEM_PROMPT_FILE = "prompts/system_prompt.md"

GOAL = ("You are Swiggy Care Copilot. Answer the customer's care question using only the care policy "
        "handbook text given in the Context.")
CONSTRAINT = ("- Answer only from the Context. Do not use outside knowledge.\n"
              "- Cite the source tag of the chunk you used, such as [P05] or [MEMORY].\n"
              f"- If the Context is marked insufficient or does not contain the answer, reply exactly: {REFUSAL}\n"
              "- Keep the answer under 80 words.")
FORMAT = "One short paragraph that answers the question, ending with the source tag in square brackets, e.g. ... [P02]"
EXAMPLE = ("Example 1\n"
           "Context: [P07] P07 - Order Cancellation: An order can be cancelled free of charge within 60 seconds "
           "of placing it.\n"
           "Question: Can I cancel my order for free?\n"
           "Answer: P07 - Order Cancellation: An order can be cancelled free of charge within 60 seconds of "
           "placing it. [P07]\n\n"
           "Example 2\n"
           f"Context: {INSUFFICIENT}\n"
           "Question: What is the weather in Mumbai today?\n"
           f"Answer: {REFUSAL}")


def system_prompt():
    """The static part of the prompt: Goal, Constraint, Format and Example."""
    return "\n\n".join([f"## Goal\n{GOAL}", f"## Constraint\n{CONSTRAINT}",
                        f"## Format\n{FORMAT}", f"## Example\n{EXAMPLE}"])


def write_system_prompt(path=SYSTEM_PROMPT_FILE):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# System prompt (static part)\n\n" + system_prompt() + "\n")


def build_prompt(query, chunks, history=None):
    """One prompt string with Goal, Context, Constraint, Format and Example sections.
    chunks: list of {"id": source tag such as "P05" or "MEMORY", "text": ...}; empty means insufficient."""
    if chunks:
        context = "\n".join(f"[{c['id']}] {c['text']}" for c in chunks)
    else:
        context = INSUFFICIENT
    parts = [f"## Goal\n{GOAL}", f"## Context\n{context}", f"## Constraint\n{CONSTRAINT}",
             f"## Format\n{FORMAT}", f"## Example\n{EXAMPLE}"]
    if history:
        parts.append("## Conversation so far\n" + "\n".join(f"{role}: {text}" for role, text in history))
    parts.append(f"## Question\n{query}")
    return "\n\n".join(parts)


def mock_llm(prompt):
    """Deterministic stand-in for an LLM. Reads only the Context section and answers from its first chunk,
    ending with that chunk's tag. Returns exactly REFUSAL when the context is marked insufficient."""
    match = re.search(r"## Context\n(.*?)\n\n## ", prompt, flags=re.S)
    context = match.group(1).strip() if match else ""
    if not context or context.startswith("INSUFFICIENT"):
        return REFUSAL
    first = context.split("\n")[0]
    tag, text = re.match(r"\[([^\]]+)\] (.*)", first).groups()
    words = text.split()
    short = " ".join(words[:70]) + (" ..." if len(words) > 70 else "")
    return f"{short} [{tag}]"


if __name__ == "__main__":
    write_system_prompt()
    chunk = {"id": "P05", "text": "P05 - Failed Payments with Amount Deducted: If money is deducted but the order "
                                  "is not confirmed, the amount is reversed automatically within 48 hours."}
    prompt = build_prompt("Money got debited but no order", [chunk])
    print(prompt[:400])
    print("...")
    print("ANSWER:", mock_llm(prompt))
    print("SAME AGAIN:", mock_llm(prompt) == mock_llm(prompt))
    print("REFUSAL:", mock_llm(build_prompt("What is the capital of Australia?", [])))