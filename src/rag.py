"""Part D: policy chunking, embeddings, a plain-file vector store, retrieval, evaluation and grounded answers."""
import re

POLICIES = "data/raw/policies.md"
FIXED_SIZE = 200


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


if __name__ == "__main__":
    text = read_handbook()
    sec, fix = section_chunks(text), fixed_chunks(text)
    print("Section chunks:", len(sec), [c["id"] for c in sec])
    print("Fixed-size chunks:", len(fix), "from", len(text), "characters")
    print(sec[0]["text"])
    for c in mid_word_chunks(text, fix):
        print(f"--- {c['id']} (characters {c['start']} to {c['end']}, overlaps {c['policies']})")
        print(repr(c["text"]))