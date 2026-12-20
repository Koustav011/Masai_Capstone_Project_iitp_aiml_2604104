"""Part C: ticket text cleaning, Bag of Words / TF-IDF, two ticket classifiers and classify_ticket."""
import math
import re
import string

import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

RAW_TICKETS = "data/raw/tickets.csv"
RS = 42
CATEGORIES = ["late_delivery", "wrong_or_missing_item", "payment_failure", "refund_status",
              "food_quality", "app_or_account"]

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
ORDER_RE = re.compile(r"\border\s*#?\s*ord\d+\b|#?\bord\d+\b")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
PUNCT_DIGIT_RE = re.compile(r"[%s0-9]" % re.escape(string.punctuation))
stemmer = PorterStemmer()


# ---------------------------------------------------------------- C1 text cleaning
def clean_text(s):
    """Lowercase, remove web addresses, order references, mentions and hashtags,
    remove punctuation and digits, and return the list of words."""
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = ORDER_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = PUNCT_DIGIT_RE.sub(" ", s)
    return s.split()


def preprocess(s):
    """clean_text, then drop English stop words and apply Porter stemming."""
    return [stemmer.stem(w) for w in clean_text(s) if w not in ENGLISH_STOP_WORDS]


def light_clean(s):
    """Cleaned words joined back into one sentence (not stemmed), used for sentence embeddings."""
    return " ".join(clean_text(s))

# ---------------------------------------------------------------- C2 Bag of Words and TF-IDF
def identity(tokens):
    """The tickets are already split into words, so the vectorisers use them as they are."""
    return tokens


def matrix_summary(prepped):
    """Vocabulary size, shape and % of zero cells of the Bag-of-Words and TF-IDF matrices."""
    bow = CountVectorizer(analyzer=identity).fit(prepped)
    tfidf = TfidfVectorizer(analyzer=identity).fit(prepped)
    rows = {}
    for name, vec in [("Bag of Words", bow), ("TF-IDF", tfidf)]:
        m = vec.transform(prepped)
        rows[name] = {"shape": str(m.shape),
                      "zero_cells_pct": round(100 * (1 - m.nnz / (m.shape[0] * m.shape[1])), 2)}
    return len(bow.vocabulary_), pd.DataFrame(rows).T


def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of term in corpus[doc_index]. corpus is a list of word lists.
    TF = count of term in the document / total terms in the document.
    IDF = log(total documents / documents containing the term), natural log."""
    doc = corpus[doc_index]
    tf = doc.count(term) / len(doc) if doc else 0.0
    docs_with_term = sum(1 for d in corpus if term in d)
    idf = math.log(len(corpus) / docs_with_term) if docs_with_term else 0.0
    return tf * idf


def read_tickets_raw():
    return pd.read_csv(RAW_TICKETS)


if __name__ == "__main__":
    tickets = read_tickets_raw()
    prepped = [preprocess(t) for t in tickets["ticket_text"]]
    vocab, summary = matrix_summary(prepped)
    print("Vocabulary size:", vocab)
    print(summary.to_string())
    doc_i = next(i for i, p in enumerate(prepped) if "refund" in p)
    doc = prepped[doc_i]
    print("Ticket row", doc_i, ":", tickets["ticket_text"][doc_i])
    print("Words:", doc)
    print("tfidf_manual(refund) =", round(tfidf_manual(prepped, doc_i, "refund"), 6))
    top = sorted({w: tfidf_manual(prepped, doc_i, w) for w in set(doc)}.items(), key=lambda kv: -kv[1])[:5]
    for w, v in top:
        print(f"  {w:<10} {v:.6f}")