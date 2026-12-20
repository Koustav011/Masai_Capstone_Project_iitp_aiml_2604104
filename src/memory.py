"""Part E: conversation memory: buffer, key facts and vector memory with a context-window guard."""
import re

MAX_CONTEXT_TOKENS = 150
NAME_RE = re.compile(r"\b(?:I am|My name is)\s+([A-Z][a-z]+)")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-z]+)")
ORDER_RE = re.compile(r"\bORD\d{6}\b")


def count_tokens(text):
    """Approximate tokens as whitespace-separated words."""
    return len(str(text).split())


class Memory:
    def __init__(self):
        self.buffer = []        # every turn: {"role": "user" or "AI", "text": ...}
        self.facts = {}         # name, city, last_order_id
        self.vectors = []       # user turns: {"turn": n, "text": ..., "vector": ...}

    # ------------------------------------------------------------ writing
    def update_facts(self, text):
        """Update the key facts from one user message."""
        name, city = NAME_RE.search(text), CITY_RE.search(text)
        orders = ORDER_RE.findall(text)
        if name:
            self.facts["name"] = name.group(1)
        if city:
            self.facts["city"] = city.group(1)
        if orders:
            self.facts["last_order_id"] = orders[-1]

    def add_user(self, text):
        """Store a user turn in the buffer, the key facts and the vector memory. Returns its turn number."""
        from src.text import embed
        self.buffer.append({"role": "user", "text": text})
        self.update_facts(text)
        turn = len(self.vectors) + 1
        self.vectors.append({"turn": turn, "text": text, "vector": embed([text])[0]})
        return turn

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text})

    # ------------------------------------------------------------ reading
    def fact(self, key, default="unknown"):
        """Read a key fact without ever raising an error."""
        return self.facts.get(key, default)

    def recall(self, query, k=2, before_turn=None):
        """The k past user turns most similar to the query by cosine similarity (turns before before_turn)."""
        from src.rag import cosine_sim
        from src.text import embed
        q = embed([query])[0]
        past = [v for v in self.vectors if before_turn is None or v["turn"] < before_turn]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])} for v in past]
        return sorted(scored, key=lambda r: -r["score"])[:k]

    def history_for_prompt(self):
        """The most recent turns that fit within MAX_CONTEXT_TOKENS. Returns (turns, tokens, dropped)."""
        kept, tokens = [], 0
        for turn in reversed(self.buffer):
            size = count_tokens(turn["text"])
            if tokens + size > MAX_CONTEXT_TOKENS:
                break
            kept.insert(0, turn)
            tokens += size
        return kept, tokens, len(kept) < len(self.buffer)


if __name__ == "__main__":
    m = Memory()
    m.add_user("Hi, I am Aarav from Pune.")
    m.add_ai("Hello Aarav, how can I help?")
    m.add_user("My order ORD000266 was very late.")
    m.add_ai("word " * 140)
    m.add_user("How do I change my registered mobile number?")
    print("Facts:", m.facts, " Missing fact:", m.fact("email"))
    view, tokens, dropped = m.history_for_prompt()
    print("Buffer turns:", len(m.buffer), " In view:", len(view), " Tokens:", tokens, " Dropped:", dropped)
    print("Recall:", [(r["turn"], round(r["score"], 3)) for r in m.recall("changing my number", k=2)])