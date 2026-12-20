"""Part C: ticket text cleaning, Bag of Words / TF-IDF, two ticket classifiers and classify_ticket."""
import math
import re
import string

import joblib
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RAW_TICKETS = "data/raw/tickets.csv"
TFIDF_MODEL = "models/ticket_tfidf_v1.pkl"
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

# ---------------------------------------------------------------- C3 and C4 TF-IDF + logistic regression
def split_tickets(tickets):
    """80/20 split, random_state=42, stratified on category. Returns train and test tables."""
    return train_test_split(tickets, test_size=0.2, random_state=RS, stratify=tickets["category"])


def per_class_metrics(y_true, y_pred):
    """Per-class precision, recall, F1 and support, plus the macro-F1."""
    rep = classification_report(y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0)
    table = pd.DataFrame({c: rep[c] for c in CATEGORIES}).T[["precision", "recall", "f1-score", "support"]]
    return table, f1_score(y_true, y_pred, labels=CATEGORIES, average="macro")


def confusion_table(y_true, y_pred):
    """6 x 6 confusion matrix with readable labels (rows = true category)."""
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CATEGORIES),
                        index=[f"true {c}" for c in CATEGORIES], columns=[f"pred {c}" for c in CATEGORIES])


def train_tfidf_classifier(train):
    """TF-IDF (fitted on training tickets only, inside the pipeline) + logistic regression. Saves the pipeline."""
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer=preprocess)),
                     ("clf", LogisticRegression(max_iter=2000, random_state=RS))])
    pipe.fit(train["ticket_text"], train["category"])
    joblib.dump(pipe, TFIDF_MODEL)
    return pipe


def read_tickets_raw():
    return pd.read_csv(RAW_TICKETS)


if __name__ == "__main__":
    # Import by name so the saved pipeline points to src.text.preprocess, not __main__.preprocess
    from src.text import read_tickets_raw, split_tickets, train_tfidf_classifier, per_class_metrics, confusion_table
    tickets = read_tickets_raw()
    print(tickets["category"].value_counts().to_string())
    train, test = split_tickets(tickets)
    print("Train:", len(train), " Test:", len(test))
    pipe = train_tfidf_classifier(train)
    pred = pipe.predict(test["ticket_text"])
    table, macro_f1 = per_class_metrics(test["category"], pred)
    print(table.round(4).to_string())
    print("Macro-F1:", round(macro_f1, 4))
    print(confusion_table(test["category"], pred).to_string())