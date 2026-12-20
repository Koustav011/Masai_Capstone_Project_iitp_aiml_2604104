"""Part C: ticket text cleaning, Bag of Words / TF-IDF, two ticket classifiers and classify_ticket."""
import json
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
MLP_MODEL = "models/ticket_mlp_v1.pt"
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384
ROUTER = "models/ticket_router.json"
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

# ---------------------------------------------------------------- C5 sentence embeddings + PyTorch network
_encoder = None


def embed(texts):
    """Lightly clean each ticket and encode it with all-MiniLM-L6-v2 into a (n, 384) array."""
    global _encoder
    from sentence_transformers import SentenceTransformer
    if _encoder is None:
        _encoder = SentenceTransformer(EMBED_MODEL)
    vectors = _encoder.encode([light_clean(t) for t in texts], batch_size=64, show_progress_bar=False)
    assert vectors.shape[1] == EMBED_DIM, f"expected {EMBED_DIM} columns, got {vectors.shape[1]}"
    return vectors


def build_mlp(hidden=128, dropout=0.3):
    """Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6). Outputs raw logits."""
    import torch.nn as nn
    return nn.Sequential(nn.Linear(EMBED_DIM, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, len(CATEGORIES)))


def train_mlp(train, test, epochs=200, lr=1e-3, weight_decay=1e-4):
    """Train the network on the same split. Returns the loss table, test predictions,
    train accuracy and test accuracy, and saves the weights to models/ticket_mlp_v1.pt."""
    import torch
    import torch.nn as nn
    torch.manual_seed(RS)
    X_train = torch.tensor(embed(train["ticket_text"]), dtype=torch.float32)
    X_test = torch.tensor(embed(test["ticket_text"]), dtype=torch.float32)
    y_train = torch.tensor([CATEGORIES.index(c) for c in train["category"]])
    y_test = torch.tensor([CATEGORIES.index(c) for c in test["category"]])
    net = build_mlp()
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    rows = []
    for epoch in range(1, epochs + 1):
        net.train()
        optimiser.zero_grad()                # 1. clear gradients
        logits = net(X_train)                # 2. forward pass (raw logits)
        loss = loss_fn(logits, y_train)      # 3. loss on integer class indices
        loss.backward()                      # 4. backward pass
        optimiser.step()                     # 5. parameter update
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                test_loss = loss_fn(net(X_test), y_test).item()
            rows.append({"epoch": epoch, "train_loss": loss.item(), "test_loss_monitor_only": test_loss})
    net.eval()
    with torch.no_grad():
        pred = [CATEGORIES[i] for i in net(X_test).argmax(dim=1).tolist()]
        train_acc = (net(X_train).argmax(dim=1) == y_train).float().mean().item()
    test_acc = (torch.tensor([CATEGORIES.index(c) for c in pred]) == y_test).float().mean().item()
    torch.save(net.state_dict(), MLP_MODEL)
    return pd.DataFrame(rows), pred, train_acc, test_acc

# ---------------------------------------------------------------- C6 compare, errors and classify_ticket
def mlp_probabilities(texts):
    """Softmax probabilities from the saved network for a list of tickets (rows follow CATEGORIES)."""
    import torch
    net = build_mlp()
    net.load_state_dict(torch.load(MLP_MODEL, map_location="cpu"))
    net.eval()
    with torch.no_grad():
        logits = net(torch.tensor(embed(texts), dtype=torch.float32))
        return torch.softmax(logits, dim=1).numpy()


def tfidf_probabilities(texts):
    """Probabilities from the saved TF-IDF pipeline, with columns put in CATEGORIES order."""
    pipe = joblib.load(TFIDF_MODEL)
    prob = pipe.predict_proba(list(texts))
    order = [list(pipe.classes_).index(c) for c in CATEGORIES]
    return prob[:, order]


def compare_classifiers(test):
    """Per-class F1 and macro-F1 of both saved classifiers on the test set, plus their predictions."""
    preds = {"TF-IDF + LR": [CATEGORIES[i] for i in tfidf_probabilities(test["ticket_text"]).argmax(axis=1)],
             "Embeddings + MLP": [CATEGORIES[i] for i in mlp_probabilities(test["ticket_text"]).argmax(axis=1)]}
    table = {}
    for name, pred in preds.items():
        per_class, macro_f1 = per_class_metrics(test["category"], pred)
        table[name] = list(per_class["f1-score"]) + [macro_f1]
    return pd.DataFrame(table, index=CATEGORIES + ["macro-F1"]), preds


def wrong_predictions(test, preds, first, limit=6):
    """Distinct wrong test tickets: the `first` classifier's errors, then the other one's."""
    rows = []
    for name in [first] + [n for n in preds if n != first]:
        for text, true, pred in zip(test["ticket_text"], test["category"], preds[name]):
            if true != pred and text not in [r["ticket_text"] for r in rows] and len(rows) < limit:
                rows.append({"classifier": name, "ticket_text": text, "true": true, "predicted": pred})
    return pd.DataFrame(rows)


def save_router(chosen):
    """Record which classifier classify_ticket uses ("mlp" or "tfidf")."""
    with open(ROUTER, "w", encoding="utf-8") as f:
        json.dump({"chosen": chosen}, f)


def classify_ticket(text):
    """Return (category, confidence) for one ticket using the chosen classifier."""
    with open(ROUTER, encoding="utf-8") as f:
        chosen = json.load(f)["chosen"]
    prob = mlp_probabilities([text])[0] if chosen == "mlp" else tfidf_probabilities([text])[0]
    i = int(prob.argmax())
    return CATEGORIES[i], float(prob[i])


def read_tickets_raw():
    return pd.read_csv(RAW_TICKETS)


if __name__ == "__main__":
    tickets = read_tickets_raw()
    train, test = split_tickets(tickets)
    comparison, preds = compare_classifiers(test)
    print(comparison.round(4).to_string())
    chosen = "mlp" if comparison.loc["macro-F1", "Embeddings + MLP"] > comparison.loc["macro-F1", "TF-IDF + LR"] else "tfidf"
    save_router(chosen)
    print("Chosen:", chosen)
    first = "Embeddings + MLP" if chosen == "mlp" else "TF-IDF + LR"
    pd.set_option("display.max_colwidth", 90)
    print(wrong_predictions(test, preds, first).to_string(index=False))
    print(classify_ticket("my order has not arrived and it is late"))