"""Write the Markdown reports in docs/."""
from src.data import read_orders, audit_orders, clean_orders, iqr_fences, to_markdown_table
from src.features import build_features, DISTANCE_LABELS


def raw_audit_lines(raw):
    """Markdown lines describing the raw orders before any cleaning."""
    a = audit_orders(raw)
    rows, cols = a["shape"]
    return [
        "## Raw orders (data/raw/orders.csv, before any cleaning)",
        "",
        f"- Shape: {rows} rows x {cols} columns",
        f"- Fully duplicated rows: {a['duplicate_rows']}",
        f"- Distinct order_id values: {raw['order_id'].nunique()}",
        f"- Distinct customers: {raw['customer_id'].nunique()}",
        "",
        "### Column types and missing values",
        "",
        to_markdown_table(a["dtypes"].to_frame("dtype").join(a["missing"].rename("missing"))),
        "",
        "### Numeric summary (df.describe())",
        "",
        to_markdown_table(a["describe"].T),
        "",
    ]


def cleaning_lines(raw):
    """Markdown lines showing what clean_orders changed and why."""
    unique = raw.drop_duplicates()
    clean = clean_orders(raw)
    low, high = iqr_fences(unique["order_value_inr"])
    rating_median = unique["restaurant_rating"].median()
    age_median = unique["customer_age"].median()
    n_flag = int(clean["is_high_value_order"].sum())
    return [
        "## Cleaning (src/data.py: clean_orders)",
        "",
        "| Check | Raw | After removing exact duplicates | Cleaned |",
        "|---|---|---|---|",
        f"| Rows | {len(raw)} | {len(unique)} | {len(clean)} |",
        f"| Missing restaurant_rating | {raw['restaurant_rating'].isna().sum()} | "
        f"{unique['restaurant_rating'].isna().sum()} | {clean['restaurant_rating'].isna().sum()} |",
        f"| Missing customer_age | {raw['customer_age'].isna().sum()} | "
        f"{unique['customer_age'].isna().sum()} | {clean['customer_age'].isna().sum()} |",
        f"| Duplicate rows | {raw.duplicated().sum()} | 0 | 0 |",
        f"| Distinct order_id | {raw['order_id'].nunique()} | {unique['order_id'].nunique()} | "
        f"{clean['order_id'].nunique()} |",
        "",
        "### Duplicates",
        "",
        "Exact duplicate rows are removed, keeping the first copy. "
        "All 21 columns, including order_id, wereidentical, so duplicate records were removed to avoid double counting",
        "",
        "### Dates",
        "",
        "order_date is parsed with the explicit format %d-%m-%Y (DD-MM-YYYY).",
        "",
        "### Missing values",
        "",
        f"- restaurant_rating: filled with the median, {rating_median}. "
        "The median rating of 4.1 was used to fill missing values as ratings ranged from 2.5 to 5 with only a slight skew.",
        f"- customer_age: filled with the median, {age_median}. "
        "The median age of 41 was used to fill missing values as it represents a typical age and is less affected by extreme values.",
        "- Trade-off: filling with one value reduces variation and can hide group differences.",
        "",
        "### High-value orders",
        "",
        f"IQR fences for order_value_inr: {low:.1f} to {high:.1f}. "
        f"is_high_value_order flags {n_flag} orders ({100 * n_flag / len(clean):.2f}%), "
        "far more than the 8 injected extreme values. "
        "The 410 outliers accounted for 10.25% of total orders. Since most were genuine high-value orders, they were flagged and retained to avoid losing useful data.",
        "",
        "### Known data limitation",
        "",
        "The synthetic orders do not always follow the policy handbook. For example, "
        "ORD003542 is a Cash on Delivery order worth INR 8,303, above the INR 2,000 cash cap "
        "in policy P06. It is kept as it is and reported here.",
        "",
    ]

def feature_lines():
    """Markdown lines explaining the feature choices in src/features.py."""
    feats = build_features(clean_orders(read_orders()))
    bands = feats["distance_band"].value_counts().reindex(DISTANCE_LABELS)
    return [
        "## Features (src/features.py: build_features)",
        "",
        f"orders_features.csv has {feats.shape[0]} rows and {feats.shape[1]} columns.",
        "",
        "### Distance bands",
        "",
        "Edges in km: [0, 2) short, [2, 5) local, [5, 8) medium, [8, infinity) long. "
        "The left edge is included, so exactly 2, 5 and 8 km fall into the higher band, "
        "and every order lands in one band.",
        "",
        to_markdown_table(bands.to_frame("orders")),
        "",
        "### Membership level encoding",
        "",
        "Mapping: Basic = 0, Silver = 1, Gold = 2. "
        "Alphabetical sorting gives Basic = 0, Gold = 1 and Silver = 2. This gives the wrong order because Gold is the highest membership level.",
        "",
        "### No scaling here",
        "",
        "build_features does not scale any column; scaling is fitted inside modelling in Part B. "
        "Scaling was done using only the training data to prevent information from the test data from entering the training process.",
        "",
        "Known simplification: the medians used for filling, the IQR fences, and (in Part B) "
        "the customer segments are computed on all 4,000 orders before the train/test split, "
        "so test rows have a small influence on these shared statistics.",
        "",
    ]

def write_data_audit(path="docs/data_audit.md"):
    """Audit the raw orders, describe the cleaning and save docs/data_audit.md."""
    raw = read_orders()
    lines = ["# Data audit", "", "Command: `python -m src.reports`", ""]
    lines += raw_audit_lines(raw)
    lines += cleaning_lines(raw)
    lines += feature_lines()
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote", path)


if __name__ == "__main__":
    write_data_audit()


def segment_lines():
    """Markdown lines for Part B task 1 (customer segments)."""
    from src.segments import build_segments
    k_table, seg_profile = build_segments()
    return [
        "## B1. Customer segments (src/segments.py)",
        "",
        "Inputs per customer (1,048 customers): orders_last_90d, avg_order_value_inr, "
        "customer_tenure_days, standardised, then K-Means with random_state=42 and n_init=20.",
        "",
        to_markdown_table(k_table.round(4)),
        "",
        "K = 3 has the highest silhouette score of 0.700, followed by K = 4 with 0.582. Inertia drops by 68.4% from K = 2 to 3 and only 22.2% from K = 3 to 4. This shows that adding more groups after K = 3 gives less improvement. The three groups represent new and occasional customers, regular customers and customers who place high-value orders."
        "",
        "### Segment profiles",
        "",
        to_markdown_table(seg_profile.round(3)),
        "",
        "Refund rates describe the segments after fitting; refund_requested was not a clustering input.",
        "",
    ]

def split_baseline_lines():
    """Markdown lines for Part B tasks 2 and 3 (split and baselines)."""
    from src.train import split_data, split_counts, run_baselines
    train, test = split_data()
    acc, m, _ = run_baselines(train, test)
    return [
        "## B2. Train/test split (src/train.py)",
        "",
        "80/20 split of orders_model.csv, stratified on refund_requested, random_state=42. "
        "segment and distance_band are one-hot encoded; the model uses 40 input columns.",
        "",
        to_markdown_table(split_counts(train, test).round(4)),
        "",
        "## B3. Baselines",
        "",
        f"Always predicting no refund gives test accuracy {acc:.5f} but catches 0 of the "
        f"{int(m['FN'] + m['TP'])} refund requests. "
        "About 89% of orders have no refund requests, so a model that always predicts no refund can still achieve high accuracy. However, it would miss all 85 refund requests, making accuracy alone a poor measure of model performance.",
        "",
        "Logistic regression (StandardScaler fitted on the training part only, inside a pipeline), "
        "test set, threshold 0.5:",
        "",
        "| Actual / Predicted | No refund | Refund |",
        "|---|---|---|",
        f"| No refund | TN = {m['TN']} | FP = {m['FP']} |",
        f"| Refund | FN = {m['FN']} | TP = {m['TP']} |",
        "",
        f"Precision {m['precision']:.4f}, recall {m['recall']:.4f}, F1 {m['f1']:.4f}, "
        f"ROC AUC {m['roc_auc']:.4f}.",
        "",
    ]

def model_comparison_lines():
    """Markdown lines for Part B task 4 (random forest, XGBoost and 5-fold CV)."""
    from src.train import split_data, compare_models
    train, test = split_data()
    table, fitted = compare_models(train, test)
    oob = fitted["Random forest"].oob_score_
    cols = ["train_auc", "cv_auc_mean", "cv_auc_std", "gap", "precision", "recall", "f1", "roc_auc"]
    return [
        "## B4. Random forest, XGBoost and 5-fold cross-validation",
        "",
        "5-fold stratified CV on the training part (ROC AUC), then test metrics at threshold 0.5. "
        "gap = train AUC minus CV AUC.",
        "",
        to_markdown_table(table[cols].astype(float).round(4)),
        "",
        f"Random forest out-of-bag accuracy: {oob:.4f}.",
        "",
        "Random Forest and XGBoost showed signs of overfitting as both scored nearly 1.0 on training data but had much lower cross-validation scores, with a gap of around 0.27. Logistic Regression performed better with the highest CV AUC of 0.763 and the smallest gap of 0.028.",
        "",
    ]

def tuning_lines():
    """Markdown lines for Part B task 5 (tuning and champion)."""
    from src.train import split_data, tune_models, RF_GRID, N_ITER, TUNING_SCORING
    train, test = split_data()
    table, grid, rand, champion, champion_model = tune_models(train, test)
    xgb_params = {k: round(float(v), 4) if isinstance(v, float) else v
                  for k, v in rand.best_params_.items()}
    cols = ["cv_avg_precision", "precision", "recall", "f1", "roc_auc"]
    return [
        "## B5. Tuning",
        "",
        f"Both searches use 5-fold stratified CV on the training part, scored on `{TUNING_SCORING}`.",
        "",
        f"- Random forest, GridSearchCV over {RF_GRID}: {len(grid.cv_results_['params'])} combinations.",
        f"- XGBoost, RandomizedSearchCV with n_iter={N_ITER}: {N_ITER} combinations.",
        "",
        f"Random forest best_params_: `{grid.best_params_}`",
        "",
        f"XGBoost best_params_: `{xgb_params}`",
        "",
        to_markdown_table(table[cols].astype(float).round(4)),
        "",
        f"Champion: **{champion}** (highest CV average precision of the two tuned models; "
        "test numbers were not used to choose).",
        "",
        "Average precision was used because refund requests are less common, and accuracy alone can be misleading. Tuned XGBoost was selected as the best of the two tuned models, but its test AUC was slightly lower than that of untuned Logistic Regression.",
        "",
    ], champion_model

def threshold_lines(champion_model):
    """Markdown lines for Part B task 6 (threshold chosen by cost)."""
    from src.train import split_data, model_inputs, threshold_table, TARGET, COST_FP, COST_FN
    _, test = split_data()
    prob = champion_model.predict_proba(model_inputs(test))[:, 1]
    th = threshold_table(test[TARGET], prob)
    best = float(th.loc[th["cost_inr"].idxmin(), "threshold"])
    return [
        "## B6. Decision threshold with a cost",
        "",
        f"Champion probabilities on the test set. A false positive costs INR {COST_FP} (a check that "
        f"was not needed) and a false negative costs INR {COST_FN} (a refund that was not prevented).",
        "",
        to_markdown_table(th.set_index("threshold").astype(float).round(4)),
        "",
        f"Cheapest threshold: **{best}**, saved as `RISK_THRESHOLD = {best}` in `src/predict.py`.",
        "",
        "A threshold of 0.2 was selected because missing a refund request costs more than a false alarm, reducing the total cost from INR 8,175 to INR 6,300. However, selecting the threshold on the test data may give overly optimistic results on new orders.",
        "",
    ]

def interpretation_lines():
    """Markdown lines for Part B task 7 (L1 vs L2 and feature importance)."""
    from src.train import split_data, l1_l2_coefficients, forest_importance, C_VALUE
    train, test = split_data()
    coefs = l1_l2_coefficients(train)
    removed = list(coefs.index[coefs["L1 coefficient"] == 0])
    imp = forest_importance(train, test)
    return [
        "## B7. Regularization and interpretation",
        "",
        f"Logistic regression with standardised inputs, C={C_VALUE}, liblinear solver.",
        "",
        f"- L2: {int((coefs['L2 coefficient'] == 0).sum())} of {len(coefs)} coefficients are exactly zero.",
        f"- L1: {len(removed)} of {len(coefs)} coefficients are exactly zero. L1 removes: "
        + ", ".join(f"`{r}`" for r in removed) + ".",
        "",
        "Top 10 coefficients by size:",
        "",
        to_markdown_table(coefs.head(10).round(4)),
        "",
        "Random forest (untuned, 300 trees): top 10 features by impurity importance, with "
        "permutation importance on the test set (drop in ROC AUC, 10 repeats):",
        "",
        to_markdown_table(imp.round(4)),
        "",
        "Delivery delay and restaurant rating were the most important factors, as customers are more likely to request refunds for late deliveries or poor service. Order value, distance and customer tenure ranked high, but shuffling their values had little effect on the model's performance.",
        "",
    ]

def fairness_lines(champion_model):
    """Markdown lines for Part B task 8 (fairness by city tier)."""
    from src.train import split_data, model_inputs, fairness_table
    from src.predict import RISK_THRESHOLD
    _, test = split_data()
    prob = champion_model.predict_proba(model_inputs(test))[:, 1]
    fair = fairness_table(test, prob, RISK_THRESHOLD)
    gap = (fair.loc["Metro"] - fair.loc["Tier-2"]).abs()
    return [
        "## B8. Fairness check (city_tier)",
        "",
        f"Champion on the test set at `RISK_THRESHOLD = {RISK_THRESHOLD}`.",
        "",
        to_markdown_table(fair.astype(float).round(4)),
        "",
        f"- Demographic parity gap (share flagged as risky): {gap['flagged_pct']:.2f} percentage points.",
        f"- Equalized odds: recall gap {gap['recall']:.4f}, precision gap {gap['precision']:.4f}.",
        "",
        "The 6.2 percentage point gap may be reasonable because Tier-2 orders have longer delivery delays on average. However, there were only 18 refund requests in Tier-2 cities, so even a few orders can change the results. If the gap becomes too large, I would check the data for bias and retrain the model if needed.",
        "",
    ]

def versioning_lines():
    """Markdown lines for Part B task 9 (model versions), read from models/model_registry.md."""
    with open("models/model_registry.md", encoding="utf-8") as f:
        registry = f.read().replace("# Model registry", "").strip()
    return [
        "## B9. Versioning",
        "",
        "`models/model_v1.pkl` is the untuned logistic regression baseline and `models/model_v2.pkl` "
        "is the champion. Both are saved with joblib together with their input columns, and "
        "`load_model(\"v1\")` / `load_model(\"v2\")` in `src/predict.py` load them.",
        "",
        registry,
        "",
    ]


def write_modelling_report(path="docs/modelling_report.md"):
    """Build docs/modelling_report.md from each Part B step."""
    lines = ["# Modelling report (Part B)", "", "Command: `python -c \"from src.reports import "
             "write_modelling_report; write_modelling_report()\"`", ""]
    lines += segment_lines()
    lines += split_baseline_lines()
    lines += model_comparison_lines()
    tune_lines, champion_model = tuning_lines()
    lines += tune_lines
    lines += threshold_lines(champion_model)
    lines += interpretation_lines()
    lines += fairness_lines(champion_model)
    lines += versioning_lines()
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote", path)


    # ================================================================ Part C: docs/text_report.md
def text_cleaning_lines(tickets):
    """Section 1: five original tickets next to their cleaned forms."""
    from src.text import clean_text, preprocess
    show = tickets["ticket_text"][tickets["ticket_text"].str.contains(r"#|@|http", regex=True)].head(5)
    rows = ["| original | clean_text | preprocess |", "|---|---|---|"]
    rows += [f"| {t} | {' '.join(clean_text(t))} | {' '.join(preprocess(t))} |" for t in show]
    return [
        "## C1. Text cleaning",
        "",
        "`clean_text` lowercases, removes web addresses, order references (`order #ORD000123`), mentions and "
        "hashtags with regular expressions, removes punctuation and digits, and splits into words. `preprocess` "
        "also removes scikit-learn's English stop words and applies Porter stemming (NLTK). Checked on all 900 "
        "tickets: no web address, mention, hashtag, order reference, punctuation or digit is left.",
        "",
    ] + rows + [
        "",
        "### Stemming versus lemmatization",
        "",
        "| word | Porter stem (chosen) | WordNet lemma |",
        "|---|---|---|",
        "| delivered | deliv | deliver |",
        "| verification | verif | verification |",
        "| continue | continu | continue |",
        "",
        "I chose stemming. For routing we only need words with the same meaning to land in the same bucket, "
        "and stemming does that quickly without a dictionary; the odd-looking stems do not matter because "
        "only the classifier reads them.",
        "",
    ]


def text_tfidf_lines(tickets):
    """Section 2 and 3: matrix sizes, manual TF-IDF arithmetic, top terms and class balance."""
    import math
    from src.text import preprocess, matrix_summary, tfidf_manual
    prepped = [preprocess(t) for t in tickets["ticket_text"]]
    vocab, summary = matrix_summary(prepped)
    doc_i = next(i for i, p in enumerate(prepped) if "refund" in p)
    doc, term = prepped[doc_i], "refund"
    count, docs_with = doc.count(term), sum(1 for d in prepped if term in d)
    tf, idf = count / len(doc), math.log(len(prepped) / docs_with)
    top = sorted({w: tfidf_manual(prepped, doc_i, w) for w in set(doc)}.items(), key=lambda kv: -kv[1])[:5]
    return [
        "## C2. Bag of Words and TF-IDF",
        "",
        f"Vocabulary size: {vocab} stemmed terms.",
        "",
        to_markdown_table(summary),
        "",
        f"### tfidf_manual for ticket row {doc_i} and the term `{term}`",
        "",
        f"Ticket: \"{tickets['ticket_text'][doc_i]}\"",
        "",
        f"Preprocessed words ({len(doc)}): {', '.join(doc)}",
        "",
        f"- TF = count of the term / total terms = {count} / {len(doc)} = {tf:.6f}",
        f"- IDF = ln(total tickets / tickets containing the term) = ln({len(prepped)} / {docs_with}) = {idf:.6f}",
        f"- TF-IDF = {tf:.6f} x {idf:.6f} = {tf * idf:.6f}",
        f"- `tfidf_manual(prepped, {doc_i}, '{term}')` returns {tfidf_manual(prepped, doc_i, term):.6f}",
        "",
        "Top five terms of this ticket under `tfidf_manual`:",
        "",
        "| term | tfidf_manual |",
        "|---|---|",
    ] + [f"| {w} | {v:.6f} |" for w, v in top] + [
        "",
        "## C3. Class balance",
        "",
        to_markdown_table(tickets["category"].value_counts().to_frame("tickets")),
        "",
    ]


def text_classifier_lines(train, test):
    """Sections 4 and 5: both classifiers' metrics, confusion matrices and the loss table."""
    from src.text import train_tfidf_classifier, train_mlp, per_class_metrics, confusion_table
    pipe = train_tfidf_classifier(train)
    pred1 = pipe.predict(test["ticket_text"])
    table1, f1_1 = per_class_metrics(test["category"], pred1)
    losses, pred2, train_acc, test_acc = train_mlp(train, test)
    table2, f1_2 = per_class_metrics(test["category"], pred2)
    return [
        "## C4. Classifier 1: TF-IDF + logistic regression",
        "",
        f"80/20 split, random_state=42, stratified on category ({len(train)} train, {len(test)} test, "
        "30 test tickets per category). The TF-IDF vectoriser is fitted inside the pipeline on training "
        "tickets only. Saved to `models/ticket_tfidf_v1.pkl`.",
        "",
        to_markdown_table(table1),
        "",
        f"Macro-F1: {f1_1:.4f}",
        "",
        "Confusion matrix (rows = true category):",
        "",
        to_markdown_table(confusion_table(test["category"], pred1)),
        "",
        "## C5. Classifier 2: sentence embeddings + PyTorch network",
        "",
        "Tickets are lightly cleaned (`clean_text`, not stemmed) and encoded with all-MiniLM-L6-v2; the code "
        "asserts the matrix has 384 columns. Network: Linear(384, 128) -> ReLU -> Dropout(0.3) -> "
        "Linear(128, 6), trained full-batch with nn.CrossEntropyLoss on raw logits and integer labels, "
        "Adam with learning rate 0.001 and weight decay 0.0001, 200 epochs, using the five steps in order: "
        "clear gradients, forward pass, loss, backward pass, update. Saved to `models/ticket_mlp_v1.pt`.",
        "",
        "Regularization: dropout of 0.3 plus a small weight decay. The network has about 50,000 weights but "
        "only 720 training tickets, so without them it could memorise the training set instead of learning "
        "patterns that carry over to new tickets.",
        "",
        "Loss every 10 epochs (the test loss is only watched, never used for training):",
        "",
        to_markdown_table(losses.set_index("epoch").round(4)),
        "",
        f"Evaluated with `net.eval()` and `torch.no_grad()`, so the test set changes no weights. "
        f"Train accuracy {train_acc:.4f}, test accuracy {test_acc:.4f}.",
        "",
        to_markdown_table(table2),
        "",
        f"Macro-F1: {f1_2:.4f}",
        "",
        "Confusion matrix (rows = true category):",
        "",
        to_markdown_table(confusion_table(test["category"], pred2)),
        "",
        "The training and test loss fall together and end almost equal (0.079 and 0.083), so the network "
        "is not overfitting. Train accuracy (0.990) is only about one point above test accuracy (0.978), "
        "which confirms it generalises well to tickets it has not seen.",
        "",
    ]


def text_comparison_lines(test):
    """Section 6: comparison table, wrong predictions and the routing choice."""
    from src.text import compare_classifiers, wrong_predictions, save_router, classify_ticket
    comparison, preds = compare_classifiers(test)
    mlp_wins = comparison.loc["macro-F1", "Embeddings + MLP"] > comparison.loc["macro-F1", "TF-IDF + LR"]
    chosen = "mlp" if mlp_wins else "tfidf"
    save_router(chosen)
    first = "Embeddings + MLP" if mlp_wins else "TF-IDF + LR"
    errors = wrong_predictions(test, preds, first)
    causes = [
    "Second complaint: the 'also' part about a wrong item outweighed the refund request.",
    "Second complaint: the 'also' part about the app crashing outweighed the refund request.",
    "Second complaint plus vocabulary overlap: 'refund' is a strong refund_status word, so it outweighed the cold food.",
    "Second complaint: the 'also' part about the promo code screen outweighed the late delivery.",
    "Vocabulary overlap: 'transaction declined' and 'balance reduced' are payment_failure words.",
    "Second complaint: 'delivery partner taking forever' is typical late_delivery wording and outweighed the missing item.",
    ]
    rows = ["| # | classifier | ticket text | true | predicted | likely cause |", "|---|---|---|---|---|---|"]
    rows += [f"| {i + 1} | {r.classifier} | {r.ticket_text} | {r.true} | {r.predicted} | {causes[i]} |"
             for i, r in enumerate(errors.itertuples())]
    return [
        "## C6. Comparison and error analysis",
        "",
        to_markdown_table(comparison.round(4)),
        "",
    ] + rows + [
        "",
        f"Chosen for routing in Parts E and F: **{first}** (saved in `models/ticket_router.json`). "
        "It has the higher macro-F1 (0.9778 against 0.95) and is better on 5 of the 6 categories. Because it works on meaning rather than exact words, it copes better with new phrasings, at the cost of a one-time model download and slower answers. ). This choice is made on the test set, as the brief allows, so its score is slightly optimistic.",
        "",
        f"Check: `classify_ticket(\"my order has not arrived and it is late\")` returns "
        f"`{classify_ticket('my order has not arrived and it is late')}`.",
        "",
    ]


def write_text_report(path="docs/text_report.md"):
    """Write docs/text_report.md for Part C (retrains both classifiers with the fixed seed)."""
    from src.text import read_tickets_raw, split_tickets
    tickets = read_tickets_raw()
    train, test = split_tickets(tickets)
    lines = ["# Text report (Part C)", "",
             "Every number below is printed by `write_text_report()` on `data/raw/tickets.csv`.", ""]
    lines += text_cleaning_lines(tickets)
    lines += text_tfidf_lines(tickets)
    lines += text_classifier_lines(train, test)
    lines += text_comparison_lines(test)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote", path)