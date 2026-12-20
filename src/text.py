"""Part C: ticket text cleaning, Bag of Words / TF-IDF, two ticket classifiers and classify_ticket."""
import re
import string

import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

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


def read_tickets_raw():
    return pd.read_csv(RAW_TICKETS)


if __name__ == "__main__":
    tickets = read_tickets_raw()
    joined = " ".join(" ".join(clean_text(t)) for t in tickets["ticket_text"])
    leftover = re.findall(r"https?|www|@|#|ord\d|[0-9]|[%s]" % re.escape(string.punctuation), joined)
    print("Tickets checked:", len(tickets), " Leftover bad characters:", len(leftover))
    sample = tickets["ticket_text"][tickets["ticket_text"].str.contains(r"#|@|http", regex=True)].head(3)
    for t in sample:
        print("ORIGINAL:  ", t)
        print("CLEAN:     ", " ".join(clean_text(t)))
        print("PREPROCESS:", " ".join(preprocess(t)))
        print()