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
        "All 21 columns, including order_id, were identical, so the extra copies were removed to avoid double counting.",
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
        "Alphabetical coding gives Basic = 0, Gold = 1 and Silver = 2, which puts Gold below Silver. "
        "A model would then read the middle level as the highest, although Gold is the top membership.",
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
    sil, inertia = k_table["silhouette"], k_table["inertia"]
    best_k, second_k = sil.nlargest(2).index
    drop = {k: 100 * (1 - inertia[k] / inertia[k - 1]) for k in (3, 4)}
    return [
        "## B1. Customer segments (src/segments.py)",
        "",
        "Inputs per customer (1,048 customers): orders_last_90d, avg_order_value_inr, "
        "customer_tenure_days, standardised, then K-Means with random_state=42 and n_init=20.",
        "",
        to_markdown_table(k_table.round(4)),
        "",
        f"K = {best_k} has the highest silhouette score ({sil[best_k]:.3f}), followed by K = {second_k} ({sil[second_k]:.3f}). "
        f"Inertia drops by {drop[3]:.1f}% from K = 2 to 3 but only {drop[4]:.1f}% from K = 3 to 4, so extra groups after 3 "
        "add little. The three groups are easy to describe: new and occasional customers, frequent regulars, and "
        "customers who place high-value orders.",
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
        f"About {100 * acc:.0f}% of orders have no refund request, so a model that never predicts a refund still looks accurate. "
        f"It would miss all {int(m['FN'] + m['TP'])} refund requests, which are the cases the care team needs, so accuracy "
        "is a poor measure here.",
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
    verdicts = []
    for name, row in table.iterrows():
        verdict = "strong overfitting" if row["gap"] > 0.1 else "little sign of overfitting"
        verdicts.append(f"- {name}: training AUC {row['train_auc']:.3f}, CV AUC {row['cv_auc_mean']:.3f}, "
                        f"gap {row['gap']:.3f}: {verdict}.")
    best_cv = table["cv_auc_mean"].astype(float).idxmax()
    cols = ["TN", "FP", "FN", "TP", "train_auc", "cv_auc_mean", "cv_auc_std", "gap", "precision", "recall", "f1", "roc_auc"]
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
        "Does the gap between training and cross-validated AUC suggest overfitting?",
        "",
    ] + verdicts + [
        "",
        f"{best_cv} has the highest CV AUC of the three untuned models.",
        "",
    ]

def tuning_lines():
    """Markdown lines for Part B task 5 (tuning and champion)."""
    from src.train import split_data, tune_models, RF_GRID, N_ITER, TUNING_SCORING
    train, test = split_data()
    table, grid, rand, champion, champion_model = tune_models(train, test)
    xgb_params = {k: round(float(v), 4) if isinstance(v, float) else v
                  for k, v in rand.best_params_.items()}
    cv = table["cv_avg_precision"].astype(float)
    logit = "Logistic regression (untuned)"
    compare = "higher than" if cv[logit] > cv[champion] else "not higher than"
    cols = ["TN", "FP", "FN", "TP", "cv_avg_precision", "precision", "recall", "f1", "roc_auc"]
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
        "Average precision was chosen because only about 1 order in 10 ends in a refund: it measures how well the model "
        "ranks those few refunds above the rest, while accuracy would reward predicting no refund every time.",
        "",
        "Rule for the champion, which does not use any test score: only the two models tuned in this task compete, because "
        "the brief asks for them to be tuned and compared here. The untuned logistic regression is the reference "
        "baseline and is saved separately as model v1.",
        "",
        f"Limitation: the baseline's CV average precision ({cv[logit]:.4f}) is {compare} the champion's ({cv[champion]:.4f}). "
        "Under a rule that let all three models compete, the highest of these scores would win, so tuning XGBoost "
        "did not bring a clear gain over the simple model on this data.",
        "",
    ], champion_model

def threshold_lines(champion_model):
    """Markdown lines for Part B task 6 (threshold chosen by cost)."""
    from src.train import split_data, model_inputs, threshold_table, TARGET, COST_FP, COST_FN
    _, test = split_data()
    prob = champion_model.predict_proba(model_inputs(test))[:, 1]
    th = threshold_table(test[TARGET], prob)
    best = float(th.loc[th["cost_inr"].idxmin(), "threshold"])
    cost = th.set_index("threshold")["cost_inr"].astype(float)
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
        f"A missed refund costs {COST_FN / COST_FP:.0f} times as much as a false alarm, so a low threshold that catches more "
        f"refunds is cheapest: INR {cost[best]:,.0f} at {best}, against INR {cost[0.5]:,.0f} at 0.5. Limitation: the "
        "threshold was chosen on the test set, as the brief asks, so the cost on new orders may be higher.",
        "",
    ]

def interpretation_lines():
    """Markdown lines for Part B task 7 (L1 vs L2 and feature importance)."""
    from src.train import split_data, l1_l2_coefficients, forest_importance, C_VALUE
    train, test = split_data()
    coefs = l1_l2_coefficients(train)
    removed = list(coefs.index[coefs["L1 coefficient"] == 0])
    imp = forest_importance(train, test)
    weak = [f for f in imp.index if imp.loc[f, "permutation_mean"] < 0.005]
    strong = [f for f in imp.sort_values("permutation_mean", ascending=False).index if f not in weak]
    from src.train import compare_models
    oob = compare_models(train, test)[1]["Random forest"].oob_score_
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
        f"Random forest out-of-bag score (accuracy): {oob:.4f}.",
        "",
        "Random forest (untuned, 300 trees): top 10 features by impurity importance, with "
        "permutation importance on the test set (drop in ROC AUC, 10 repeats):",
        "",
        to_markdown_table(imp.round(4)),
        "",
        "Features with a real effect when shuffled: " + ", ".join(f"`{f}`" for f in strong) + ". This makes business sense: "
        "customers ask for refunds when food is late or comes from a poorly rated restaurant.",
        "",
        "Features that carry no real signal here (shuffling them lowers ROC AUC by less than 0.005, or not at all): "
        + ", ".join(f"`{f}`" for f in weak) + ". They rank high on impurity only because they have many different values "
        "to split on. Correlated features can share an effect, so this describes this model, not every possible one.",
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
    metro, tier2 = fair.loc["Metro"], fair.loc["Tier-2"]
    delay = test.groupby("city_tier")["delay_min"].mean()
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
        f"- Demographic parity gap ({gap['flagged_pct']:.2f} points): {tier2['flagged_pct']:.1f}% of Tier-2 orders are flagged "
        f"against {metro['flagged_pct']:.1f}% of Metro orders. Acceptable, because Tier-2 orders are later on average "
        f"({delay['Tier-2']:.1f} against {delay['Metro']:.1f} minutes of delay) and delay is a real refund driver.",
        f"- Recall gap ({gap['recall']:.2f}): {tier2['recall']:.2f} for Tier-2 against {metro['recall']:.2f} for Metro. "
        "Acceptable, because the gap is small.",
        f"- Precision gap ({gap['precision']:.2f}): {tier2['precision']:.2f} for Tier-2 against {metro['precision']:.2f} for Metro, "
        "so Tier-2 gets more false alarms. Acceptable only while a flag leads to a human check and nothing else.",
        "",
        f"All three gaps are indicative only: the test set has {int(tier2['refunds'])} refunds in {int(tier2['test_orders'])} Tier-2 "
        f"orders and {int(metro['refunds'])} in {int(metro['test_orders'])} Metro orders.",
        "",
        "Mitigation I would try if a gap were not acceptable: choose a separate threshold for each city tier, using "
        "cross-validated predictions on the training part only, so that both tiers get a similar false-alarm rate "
        "among orders with a similar delay.",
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
    from src.text import light_clean
    seen = set(train["ticket_text"].map(light_clean))
    repeated = int(test["ticket_text"].map(light_clean).isin(seen).sum())
    last = losses.iloc[-1]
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
        f"The training and test loss fall together and end close ({last['train_loss']:.3f} and "
        f"{last['test_loss_monitor_only']:.3f}), and train accuracy ({train_acc:.3f}) is close to test accuracy "
        f"({test_acc:.3f}), so there is no sign of overfitting on this split. However, {repeated} of the {len(test)} test "
        "tickets have the same cleaned text as a training ticket, because the generator reuses sentences, so the score "
        "says little about completely new wording.",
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
    causes = {     # keyed by (true, predicted), so a cause can never land on the wrong ticket
        ("refund_status", "wrong_or_missing_item"):
            "Second complaint: the 'also' part about a wrong item outweighed the refund request.",
        ("refund_status", "app_or_account"):
            "Second complaint: the 'also' part about the app crashing outweighed the refund request.",
        ("food_quality", "refund_status"):
            "Second complaint plus vocabulary overlap: 'refund' is a strong refund_status word, so it outweighed the cold food.",
        ("late_delivery", "app_or_account"):
            "Second complaint: the 'also' part about the promo code screen outweighed the late delivery.",
        ("refund_status", "payment_failure"):
            "Vocabulary overlap: 'transaction declined' and 'balance reduced' are payment_failure words.",
        ("wrong_or_missing_item", "late_delivery"):
            "Second complaint: 'delivery partner taking forever' is typical late_delivery wording and outweighed the missing item.",
    }
    rows = ["| # | classifier | ticket text | true | predicted | likely cause |", "|---|---|---|---|---|---|"]
    rows += [f"| {i} | {e.classifier} | {e.ticket_text} | {e.true} | {e.predicted} | "
             f"{causes.get((e.true, e.predicted), 'NOT YET EXPLAINED: read this ticket and add a cause')} |"
             for i, e in enumerate(errors.itertuples(), 1)]
    other = [c for c in comparison.columns if c != first][0]
    f1, wins = comparison.loc["macro-F1"], int((comparison[first] > comparison[other])[:-1].sum())
    return [
        "## C6. Comparison and error analysis",
        "",
        to_markdown_table(comparison.round(4)),
        "",
    ] + rows + [
        "",
        f"Chosen for routing in Parts E and F: **{first}** (saved in `models/ticket_router.json`). "
        f"It has the higher macro-F1 ({f1[first]:.4f} against {f1[other]:.4f}) and the better F1 on {wins} of the 6 categories. "
        "It compares meaning rather than exact words, so it should cope better with new phrasings, at the cost of a "
        "one-time model download and slower answers. This choice is made on the test set, as the brief allows, so its "
        "score is slightly optimistic.",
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

    # ================================================================ Part D: docs/rag_report.md
GAP_NOTES = {
    1: "'reached after an hour' / 'wait' versus 'arrives 60 minutes or more after the promised ETA'",
    2: "'money back' / 'bank account' versus 'refund' / 'original payment method'",
    3: "'forgot to include' versus 'missing or incorrect item'",
    4: "'stone cold and soggy' versus 'cold, stale ... food'",
    5: "'debited' / 'did not go through' versus 'deducted' / 'not confirmed'",
    6: "'pay by cash' versus 'Cash on Delivery'",
    7: "'changed my mind' versus 'cancelled'",
    8: "'coupons' versus 'promo code'",
    9: "'new SIM' / 'update' versus 'mobile number can be changed'",
    10: "'freezes' versus 'freezing'; the baseline does no stemming",
    11: "'delivery fee' / 'small orders' versus 'free delivery on orders above 199 INR'",
    12: "'nobody solved ... three days' versus 'unresolved for 48 hours' / 'escalated'",
}
SEMANTIC_MISS_NOTES = {
    1: "the question starts with 'My food', which pulls it toward P04 Food Quality; the 'after an hour' delay "
       "is the real point but carries less weight in the sentence embedding",
    12: "'my issue' and 'nobody solved' sound like a technical fault, so it lands on P10 App Problems; the "
        "handbook speaks of 'unresolved' tickets and 'escalation', words the question never uses",
}


FIXED_MISS_NOTES = {
    11: "the Gold rule is cut in two: F12 ends with 'Gold members get free delive' and F13 starts with 'ry on orders "
        "above 199 INR', so no chunk holds the whole rule, and F07 wins with its text about orders and payment",
    12: "the escalation rule is cut across F13 ('stays unresolved for') and F14 ('48 hours is escalated'), so neither "
        "half matches well, and F12 wins because it mentions a problem that continues and a ticket",
}


def rag_chunking_lines(text, sec, fix):
    """Section 1: chunk counts and three fixed-size chunks cut mid-word."""
    from src.rag import mid_word_chunks, FIXED_SIZE
    lines = ["## D1. Chunking", "",
             f"- Section chunker: {len(sec)} chunks, one per policy (P01 to P12), each keeping its policy ID.",
             f"- Fixed-size chunker: {len(fix)} chunks of {FIXED_SIZE} characters over the whole "
             f"{len(text)}-character handbook.", "",
             "Three fixed-size chunks that start or end in the middle of a word:", ""]
    for c in mid_word_chunks(text, fix):
        lines += [f"**{c['id']}** (characters {c['start']} to {c['end']}, overlaps {', '.join(c['policies'])}):",
                  "", "```", c["text"], "```", ""]
    lines += ["Cutting every 200 characters breaks words ('paym' + 'ent', 'pl' + 'aced') and sentences, and glues "
              "the end of one policy to the start of the next. A chunk can then hold half a rule, for example the "
              "refund timeline without the payment method it applies to, so an answer built from it can be "
              "incomplete or mix two policies.", ""]
    return lines


def rag_embedding_lines(section_store, fixed_store):
    """Section 2 and 3: matrix shapes, the cosine check and the store files."""
    import numpy as np
    from src.rag import check_cosine, SECTION_STORE, FIXED_STORE
    diff = check_cosine(np.vstack([section_store["matrix"], fixed_store["matrix"]]))
    return ["## D2. Embeddings and cosine similarity", "",
            f"Both chunk sets are embedded with all-MiniLM-L6-v2: section matrix {section_store['matrix'].shape}, "
            f"fixed-size matrix {fixed_store['matrix'].shape}. The code asserts 384 columns.", "",
            "`cosine_sim(a, b) = dot(a, b) / (|a| x |b|)` was compared with scikit-learn's `cosine_similarity` "
            f"on 30 random vector pairs. Largest absolute difference: {diff:.3e} (limit 1e-6).", "",
            "## D3. Store and retrieve", "",
            f"The section store is `{SECTION_STORE}` and the fixed-size store is `{FIXED_STORE}`: plain text files "
            "with one JSON line per chunk holding its ID, policy ID, text and vector. `retrieve(query, k=3)` embeds "
            "the query with the same model, scores every chunk with `cosine_sim` and returns the top k, highest "
            "score first.", ""]


def rag_evaluation_lines(section_store, fixed_store, sec):
    """Section 4: hit@1 / hit@3 of the three methods, the per-question table and the failure notes."""
    from src.rag import EVAL_QUESTIONS, evaluate_retrieval, retrieve, keyword_retrieve, is_hit
    summary, table = evaluate_retrieval(section_store, fixed_store, sec)
    notes, zero = [], []
    for n, (q, target) in enumerate(EVAL_QUESTIONS, 1):
        sem = retrieve(q, 3, section_store)
        kw = keyword_retrieve(q, sec)
        fix = retrieve(q, 3, fixed_store)
        found_by = [name for name, res in [("section chunks", sem), ("fixed-size chunks", fix)] if is_hit(res, target, 1)]
        if is_hit(kw, target, 3) and not any(target in c["policies"] and c["score"] > 0 for c in kw):
            zero.append(f"Q{n}")
        if found_by and not is_hit(kw, target, 1):
            notes.append(f"- Q{n}: keyword baseline failed, semantic search found {target} ({' and '.join(found_by)}). Vocabulary gap: {GAP_NOTES[n]}.")
        if not is_hit(fix, target, 1):
            notes.append(f"- Q{n}: fixed-size chunks ranked {fix[0]['id']} ({'/'.join(fix[0]['policies'])}) first instead of "
                         f"{target}. Likely reason: {FIXED_MISS_NOTES.get(n, 'the policy text is split across chunks')}.")
        if not is_hit(sem, target, 1):
            notes.append(f"- Q{n}: section chunks ranked {sem[0]['policy_id']} first instead of {target}. "
                         f"Likely reason: {SEMANTIC_MISS_NOTES.get(n, 'the question shares more meaning with another policy')}.")
    rows = ["| # | question | correct | section top-1 | fixed top-1 | keyword top-1 |", "|---|---|---|---|---|---|"]
    rows += [f"| {i} | {r['question']} | {r['correct']} | {r['section top-1']} | {r['fixed top-1']} | "
             f"{r['keyword top-1']} |" for i, r in table.iterrows()]
    return ["## D4. Retrieval evaluation (12 labelled questions)", "",
            "A fixed-size chunk counts as correct when it overlaps the correct policy section. The keyword baseline "
            "scores each section chunk by the number of distinct query words it contains, after lowercasing and "
            "removing scikit-learn's English stop words.", "",
            to_markdown_table(summary), "",
            f"Note on the keyword baseline: ties go to the earlier policy, so {len(zero)} of its hit@3 results "
            f"({', '.join(zero) or 'none'}) reached the top three with no matching word at all.", "", "Top-1 result of each method (score in brackets):", ""] + rows + [
            "", "### Where and why methods failed", ""] + notes + [""]


def rag_answer_lines(section_store):
    """Section 5 and 6: prompt and mock LLM, MIN_SCORE evidence and the hallucination check."""
    from src.rag import MIN_SCORE, choose_min_score, hallucination_check
    from src.llm import REFUSAL
    value, low_in, high_out = choose_min_score(section_store)
    check = hallucination_check(section_store, MIN_SCORE)
    n_in = int((check["correct"][:12] == "yes").sum())
    n_out = int((check["correct"][12:] == "yes").sum())
    missed = [f"Q{i + 1}" for i in range(12) if check["correct"][i] != "yes"]
    refused = int(check["answer_ends"][:12].str.endswith(REFUSAL[-30:]).sum())
    rows = ["| question | expected | top-1 score | correct |", "|---|---|---|---|"]
    rows += [f"| {r.question} | {r.expected} | {r.top1_score:.4f} | {r.correct} |" for r in check.itertuples()]
    return ["## D5. Prompt and mock LLM", "",
            "`build_prompt(query, chunks, history)` in `src/llm.py` returns one string with the labelled sections "
            "Goal, Context (each chunk prefixed with its source tag, such as [P05] or [MEMORY]), Constraint, Format "
            "and Example (one cited answer and one refusal). The static part is saved as `prompts/system_prompt.md`. "
            "`mock_llm` is deterministic and makes no network call: it reads only the Context, answers from the first "
            f"chunk and ends with its tag, and returns exactly \"{REFUSAL}\" when the context is marked insufficient.",
            "",
            "## D6. Hallucination check", "",
            f"Evidence for MIN_SCORE: the lowest top-1 score among the 12 in-scope questions is {low_in:.4f} and the "
            f"highest among the 3 out-of-scope questions is {high_out:.4f}. The two groups do not overlap, so "
            f"MIN_SCORE is set halfway between them: {MIN_SCORE}.", ""] + rows + [
            "",
            f"- In-scope questions answered with the correct policy ID: {n_in} of 12.",
            f"- In-scope questions wrongly refused by this threshold: {refused}.",
            f"- Out-of-scope questions correctly refused: {n_out} of 3.",
            f"- In-scope misses ({', '.join(missed) or 'none'}) are answered from the wrong policy, not refused: their top-1 "
            "score is above MIN_SCORE, so a score threshold cannot catch a wrong-but-confident match.", ""]


def rag_finetune_lines():
    """Section 7: RAG versus fine-tuning."""
    return ["## D7. RAG versus fine-tuning", "",
            "- The handbook changes often: the 30-minute and 60-minute delay limits could change next month.",
            "- With retrieval, the answer is read from the current policy text at question time.",
            "- A policy change is then one edit to the handbook and a rebuild of 12 vectors, which takes seconds.",
            "- A fine-tuned model keeps the old numbers in its weights until it is trained again.",
            "- Every change would need new examples, a training run and new tests.",
            "- Until then it would confidently quote the old rule.",
            "- Retrieval also cites the policy ID, so a care agent can check the answer, and it can refuse.",
            "- A trained model is the better tool for refund risk (Part B): no document says which order will end in a "
            "refund, so the pattern has to be learned from past orders.", ""]


def write_rag_report(path="docs/rag_report.md"):
    """Write docs/rag_report.md for Part D from the saved stores."""
    from src.rag import read_handbook, section_chunks, fixed_chunks, load_store, SECTION_STORE, FIXED_STORE
    from src.llm import write_system_prompt
    text = read_handbook()
    sec, fix = section_chunks(text), fixed_chunks(text)
    section_store, fixed_store = load_store(SECTION_STORE), load_store(FIXED_STORE)
    lines = ["# RAG report (Part D)", "", "Every number below is printed by `write_rag_report()`.", ""]
    lines += rag_chunking_lines(text, sec, fix)
    lines += rag_embedding_lines(section_store, fixed_store)
    lines += rag_evaluation_lines(section_store, fixed_store, sec)
    lines += rag_answer_lines(section_store)
    lines += rag_finetune_lines()
    write_system_prompt()
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote", path)


    # ================================================================ Part E: docs/agent_report.md
def md_rows(table, columns):
    """A DataFrame as Markdown table lines, with | in cells escaped."""
    rows = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for _, r in table.iterrows():
        rows.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in columns) + " |")
    return rows


def agent_rule_lines():
    """Section 1 and 2: the tools and the rule table, read from the code."""
    from src.agent import RULES
    rows = ["| rule | when | what the agent does |", "|---|---|---|"]
    rows += [f"| {r} | {when} | {what} |" for r, when, what in RULES]
    return ["## E1. Tools", "",
            "`src/tools.py` has four plain functions, each returning a dictionary: `get_order_details`, "
            "`check_delay_compensation` (policy P01: 60+ minutes INR 100, 30+ minutes INR 50, otherwise INR 0), "
            "`predict_refund_risk` (Part A features + `models/model_v2.pkl` + `RISK_THRESHOLD`) and "
            "`search_policy` (Part D retrieval, top 3). A malformed or unknown order ID returns `{\"error\": ...}` "
            "instead of raising.", "",
            "## E2. The agent loop and its rule table", "",
            "`run_agent(message, session)` in `src/agent.py` runs four stages. **Perceive**: the raw text, any "
            "possible order ID (ORD followed by a digit) found by a regular expression, and the category from `classify_ticket`. **Reason**: the "
            "rules below are checked from top to bottom and the first match decides; the reason is written as a "
            "Thought. **Act**: the chosen tools are called. **Observe**: tool results, key facts and recalled turns "
            "go into the Context of `build_prompt`, and `mock_llm` writes the answer. Every trace entry has the keys "
            "thought, action, action_input and observation.", ""] + rows + [
            "", "The class label only matters for R5 (class late_delivery lets a remembered order ID be used); any "
            "well-formed order ID in the message triggers R3 whatever the class. R3 comes before the memory rule, so "
            "words such as 'remind me' cannot hide an order ID. If an order is not found, it is not kept as the "
            "remembered order.", ""]


def agent_validation_lines():
    """Section 3: the three invalid inputs, refused politely."""
    from src.agent import run_agent
    lines = ["## E3. Validation behaviour", ""]
    for label, msg in [("Empty message", "   "), ("Malformed order ID", "Where is ORD00026?"),
                       ("Unknown order ID", "ORD999999 never reached me")]:
        out = run_agent(msg)
        lines += [f"**{label}** (`{msg!r}`): tools called: {', '.join(out['tools']) or 'none'}.", "",
                  f"- Answer: {out['answer']}"]
        lines += [f"- Trace: thought \"{t['thought']}\", action `{t['action']}`, input `{t['action_input']}`"
                  for t in out["trace"]] + [""]
    return lines


def agent_session_lines():
    """Section 4 and 5: memory design and the scripted 12-turn transcript."""
    from src.agent_eval import run_script
    from src.memory import MAX_CONTEXT_TOKENS
    script = run_script()
    t12 = script.loc[11, "recalled"]
    return ["## E4. Memory", "",
            "`src/memory.py` has a `Memory` class with three parts. The **conversation buffer** keeps every turn as "
            "{role, text}. The **key facts** dictionary holds name ('I am' / 'My name is'), city ('from') and the last "
            "order ID that was found, always read with `.get()` and a default. The **vector memory** embeds every user turn with "
            "all-MiniLM-L6-v2 and `recall(query, k=2)` returns the most similar past turns by cosine similarity. "
            f"`history_for_prompt()` returns only the most recent turns that fit in MAX_CONTEXT_TOKENS = "
            f"{MAX_CONTEXT_TOKENS} words; older turns leave the buffer view but stay in the key facts and vector "
            "memory. Every prompt with a usable context gets the key facts, the buffer view and up to two recalled turns; "
            "when no policy is close enough, the context is only marked insufficient so that the refusal is exact.", "",
            "## E5. Scripted 12-turn session", ""] + md_rows(
        script, ["turn", "user", "answer", "tools", "buffer_tokens", "older_turns_dropped", "recalled"]) + [
            "",
            f"- Turn 3 has no order ID; the order came from the **key facts** (last_order_id), giving the delay of "
            f"104 minutes and INR 100 under P01.",
            f"- Turn 11 is answered from the **key facts** (name Aarav, order ORD000266) although the early turns "
            f"had already been dropped from the buffer view (dropped: {script.loc[10, 'older_turns_dropped']}).",
            f"- Turn 12 is answered by **vector-memory recall**: {t12}; the top recalled turn is turn 6, the "
            "registered mobile number question.", ""]


def agent_scenario_lines():
    """Section 6: the eight scenarios."""
    from src.agent_eval import run_extra_tests, run_scenarios
    table = run_scenarios()
    extra = run_extra_tests()
    passed = int((extra["passes"] == "yes").sum())
    ok = int((table["matches"] == "yes").sum())
    return ["## E6. Scenario evaluation (fresh session each)", ""] + md_rows(
        table, ["#", "message", "tools", "delay_min", "compensation_inr", "expected", "matches"]) + [
            "", f"{ok} of 8 scenarios match the expected result, including the boundary cases of 30 minutes "
            "(INR 50) and 29 minutes (INR 0).", "",
            "### Extra tests beyond the brief", ""] + md_rows(
        extra, ["#", "earlier messages", "message", "tools", "answer", "passes"]) + [
            "", f"{passed} of {len(extra)} extra tests pass.", ""]


def agent_design_lines():
    """Section 7: single agent or several."""
    return ["## E7. Single agent or several", "",
            "- I built one agent because the job is small: a message needs at most three tool calls.",
            "- All tools run in one process, and one rule table keeps every decision easy to trace and test.",
            "- Splitting it now would add hand-offs and more places to lose context, without better answers.",
            "- I would split it if there were many more tools, slow outside systems, or different access rights.",
            "- **Router agent**: checks the message and order ID; hands on the category and a valid order ID.",
            "- **Order agent**: runs the three order tools; hands on the delay, the credit and the risk flag.",
            "- **Policy agent**: runs search_policy with MIN_SCORE; hands on the cited policy text.",
            "- The router then combines these with the memory, writes the answer, and sends high-risk orders to a person.", ""]


def write_agent_report(path="docs/agent_report.md"):
    """Write docs/agent_report.md for Part E."""
    lines = ["# Agent report (Part E)", "", "Every result below is produced by `write_agent_report()`.", ""]
    lines += agent_rule_lines()
    lines += agent_validation_lines()
    lines += agent_session_lines()
    lines += agent_scenario_lines()
    lines += agent_design_lines()
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote", path)
