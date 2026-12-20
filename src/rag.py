"""Part D: policy chunking, embeddings, a plain-file vector store, retrieval, evaluation and grounded answers."""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from src.llm import REFUSAL, build_prompt, mock_llm
from src.text import EMBED_DIM, embed

POLICIES = "data/raw/policies.md"
FIXED_SIZE = 200
MIN_SCORE = 0.162  # midway between lowest in-scope (0.2139) and highest out-of-scope (0.1094) top-1 score
SECTION_STORE = "data/processed/policy_store_section.jsonl"
FIXED_STORE = "data/processed/policy_store_fixed.jsonl"

EVAL_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]
# ---------------------------------------------------------------- D1 chunking
def read_handbook(path=POLICIES):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_spans(text):
    """(policy_id, start, end) character positions of each '## Pxx' section in the handbook."""
    heads = list(re.finditer(r"^## (P\d{2}) - ", text, flags=re.M))
    return [(m.group(1), m.start(), heads[i + 1].start() if i + 1 < len(heads) else len(text))
            for i, m in enumerate(heads)]


def section_chunks(text):
    """One chunk per policy section, P01 to P12. Text is 'P01 - Title: body' so the title is searchable."""
    chunks = []
    for pid, start, end in section_spans(text):
        head, _, body = text[start:end].strip().partition("\n")
        title = head.replace("## ", "", 1).strip()
        chunks.append({"id": pid, "policy_id": pid, "text": f"{title}: {' '.join(body.split())}"})
    return chunks


def fixed_chunks(text, size=FIXED_SIZE):
    """Cut the whole handbook into 200-character pieces (no overlap). Each chunk records every policy
    it overlaps ('policies') and the one it overlaps most ('policy_id')."""
    spans = section_spans(text)
    chunks = []
    for n, start in enumerate(range(0, len(text), size)):
        end = min(start + size, len(text))
        overlap = {pid: max(0, min(end, e) - max(start, s)) for pid, s, e in spans}
        hit = [pid for pid, v in overlap.items() if v > 0]
        chunks.append({"id": f"F{n:02d}", "policy_id": max(overlap, key=overlap.get) if hit else "HEADER",
                       "policies": hit, "start": start, "end": end, "text": text[start:end]})
    return chunks


def mid_word_chunks(text, chunks, n=3):
    """The first n fixed-size chunks that start or end in the middle of a word."""
    def cut(i):
        return 0 < i < len(text) and text[i - 1].isalnum() and text[i].isalnum()
    return [c for c in chunks if cut(c["start"]) or cut(c["end"])][:n]

# ---------------------------------------------------------------- D2 embeddings and cosine similarity
def cosine_sim(a, b):
    """Cosine similarity of two vectors: dot(a, b) / (|a| x |b|)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def check_cosine(matrix, pairs=30):
    """Largest absolute difference between cosine_sim and scikit-learn's cosine_similarity on random pairs."""
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(pairs):
        i, j = rng.choice(len(matrix), 2, replace=False)
        mine = cosine_sim(matrix[i], matrix[j])
        lib = cosine_similarity(matrix[i:i + 1], matrix[j:j + 1])[0, 0]
        diffs.append(abs(mine - lib))
    assert max(diffs) < 1e-6
    return max(diffs)


# ---------------------------------------------------------------- D3 store and retrieve
def build_store(chunks, path):
    """Embed the chunks and write one JSON line per chunk: id, policy_id, policies, text, vector."""
    vectors = embed([c["text"] for c in chunks])
    assert vectors.shape == (len(chunks), EMBED_DIM)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vectors):
            row = {"id": c["id"], "policy_id": c["policy_id"], "policies": c.get("policies", [c["policy_id"]]),
                   "text": c["text"], "vector": [float(x) for x in v]}
            f.write(json.dumps(row) + "\n")
    return load_store(path)


def load_store(path=SECTION_STORE):
    """Read a store file back: the rows and a matrix of their vectors."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {"rows": rows, "matrix": np.array([r["vector"] for r in rows])}


def retrieve(query, k=3, store=None):
    """Embed the query, score every chunk by cosine similarity and return the top k, highest score first."""
    store = load_store(SECTION_STORE) if store is None else store
    q = embed([query])[0]
    scores = [cosine_sim(q, v) for v in store["matrix"]]
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [{"id": store["rows"][i]["id"], "policy_id": store["rows"][i]["policy_id"],
             "policies": store["rows"][i]["policies"], "text": store["rows"][i]["text"],
             "score": scores[i]} for i in order]

# ---------------------------------------------------------------- D4 evaluate retrieval
def keyword_words(s):
    """Lowercased words of s without stop words."""
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in ENGLISH_STOP_WORDS}


def keyword_retrieve(query, chunks, k=3):
    """Keyword baseline: score each chunk by how many distinct query words it contains (ties: earlier chunk)."""
    q = keyword_words(query)
    scored = sorted(enumerate(chunks), key=lambda ic: (-len(q & keyword_words(ic[1]["text"])), ic[0]))
    return [{"id": c["id"], "policy_id": c["policy_id"], "policies": c.get("policies", [c["policy_id"]]),
             "text": c["text"], "score": float(len(q & keyword_words(c["text"])))} for _, c in scored[:k]]


def is_hit(results, target, k):
    """True when the target policy is in the top k results (a fixed chunk counts if it overlaps the policy)."""
    return any(target in r["policies"] for r in results[:k])


def evaluate_retrieval(section_store, fixed_store, section_list):
    """hit@1 and hit@3 of the three methods, plus the top-1 result of each method for every question."""
    counts = {m: [0, 0] for m in ["section", "fixed", "keyword"]}
    rows = []
    for n, (q, target) in enumerate(EVAL_QUESTIONS, 1):
        results = {"section": retrieve(q, 3, section_store), "fixed": retrieve(q, 3, fixed_store),
                   "keyword": keyword_retrieve(q, section_list)}
        row = {"#": n, "question": q, "correct": target}
        for m, res in results.items():
            counts[m][0] += is_hit(res, target, 1)
            counts[m][1] += is_hit(res, target, 3)
            top = res[0]
            label = top["policy_id"] if m != "fixed" else f"{top['id']} ({'/'.join(top['policies'])})"
            row[f"{m} top-1"] = f"{label} {'OK' if is_hit(res, target, 1) else 'miss'} ({top['score']:.3f})"
        rows.append(row)
    summary = pd.DataFrame({m: {"hit@1": f"{c[0]}/12 ({100 * c[0] / 12:.1f}%)",
                                "hit@3": f"{c[1]}/12 ({100 * c[1] / 12:.1f}%)"} for m, c in counts.items()}).T
    summary.index = ["Semantic, section chunks", "Semantic, fixed-size chunks", "Keyword baseline"]
    return summary, pd.DataFrame(rows).set_index("#")

# ---------------------------------------------------------------- D6 grounded answers and hallucination check
def answer(query, store=None, min_score=None):
    """Retrieve the top 3 chunks; if the top-1 score is below MIN_SCORE, mark the context insufficient.
    Build the prompt, call mock_llm and return the answer, the sources and the top-1 score."""
    min_score = MIN_SCORE if min_score is None else min_score
    hits = retrieve(query, 3, store)
    enough = hits[0]["score"] >= min_score
    chunks = [{"id": h["policy_id"], "text": h["text"]} for h in hits] if enough else []
    return {"answer": mock_llm(build_prompt(query, chunks)),
            "sources": [h["policy_id"] for h in hits] if enough else [], "top1_score": hits[0]["score"]}


def choose_min_score(store):
    """MIN_SCORE from the evidence: halfway between the lowest in-scope and the highest out-of-scope
    top-1 score if they do not overlap, otherwise just above the highest out-of-scope score."""
    low_in = min(retrieve(q, 1, store)[0]["score"] for q, _ in EVAL_QUESTIONS)
    high_out = max(retrieve(q, 1, store)[0]["score"] for q in OUT_OF_SCOPE)
    value = (low_in + high_out) / 2 if low_in > high_out else high_out + 0.01
    return round(value, 3), low_in, high_out


def hallucination_check(store, min_score):
    """Run answer() on the 12 in-scope and 3 out-of-scope questions and mark each correct or not."""
    rows = []
    for q, target in EVAL_QUESTIONS + [(q, None) for q in OUT_OF_SCOPE]:
        a = answer(q, store, min_score)
        ok = a["answer"] == REFUSAL if target is None else a["answer"].endswith(f"[{target}]")
        rows.append({"question": q, "expected": target or "refuse", "top1_score": round(a["top1_score"], 4),
                     "answer_ends": a["answer"][-30:], "correct": "yes" if ok else "NO"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    store = load_store(SECTION_STORE)
    value, low_in, high_out = choose_min_score(store)
    print("Lowest in-scope top-1:", round(low_in, 4), " Highest out-of-scope top-1:", round(high_out, 4))
    print("Chosen MIN_SCORE:", value)
    check = hallucination_check(store, value)
    pd.set_option("display.width", 250)
    print(check.drop(columns="question").to_string())
    print("In-scope correct:", (check["correct"][:12] == "yes").sum(), "of 12")
    print("In-scope wrongly refused:", (check["answer_ends"][:12].str.endswith(REFUSAL[-30:])).sum())
    print("Out-of-scope refused:", (check["correct"][12:] == "yes").sum(), "of 3")