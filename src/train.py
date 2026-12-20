"""Part B: split the orders, train and compare refund-risk models."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import DISTANCE_LABELS

TARGET = "refund_requested"
SEGMENTS = ["Frequent regulars", "High basket buyers", "New occasional buyers"]
NOT_INPUTS = ["order_id", "customer_id", "order_date", "city", "city_tier", "cuisine_category",
              "membership_level", "payment_mode", "weather", "distance_band", "segment", TARGET]


def model_inputs(df):
    """Turn order rows into the numeric model inputs, with a fixed set of columns."""
    X = df.drop(columns=[c for c in NOT_INPUTS if c in df.columns]).astype(float)
    for band in DISTANCE_LABELS:
        X[f"distance_band_{band}"] = (df["distance_band"] == band).astype(float)
    for seg in SEGMENTS:
        X[f"segment_{seg}"] = (df["segment"] == seg).astype(float)
    return X


def split_data(path="data/processed/orders_model.csv"):
    """80/20 split, stratified on the target, random_state=42."""
    df = pd.read_csv(path)
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])
    return train, test


def split_counts(train, test):
    """Class counts and refund share of each part."""
    rows = {}
    for name, part in [("train", train), ("test", test)]:
        counts = part[TARGET].value_counts()
        rows[name] = {"no_refund": counts.get(0, 0), "refund": counts.get(1, 0),
                      "total": len(part), "refund_pct": 100 * part[TARGET].mean()}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    train, test = split_data()
    print(split_counts(train, test).round(4))
    X = model_inputs(train)
    print("Model inputs:", X.shape[1], "columns")
    print("Customers in both parts:", len(set(train.customer_id) & set(test.customer_id)))


    # ---------------------------------------------------------------- B3 baselines
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def test_metrics(y_true, prob, threshold=0.5):
    """Confusion counts and metrics for predicted probabilities at one threshold."""
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, prob)}


def logistic_model():
    """Scaler + logistic regression in one pipeline, so the scaler only sees training rows."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))


def run_baselines(train, test):
    """Always-no-refund accuracy and the logistic regression test metrics."""
    y_test = test[TARGET]
    always_no_accuracy = accuracy_score(y_test, [0] * len(y_test))
    logit = logistic_model().fit(model_inputs(train), train[TARGET])
    prob = logit.predict_proba(model_inputs(test))[:, 1]
    return always_no_accuracy, test_metrics(y_test, prob), logit


if __name__ == "__main__":
    acc, logit_metrics, _ = run_baselines(train, test)
    print("Always-no-refund accuracy:", round(acc, 5))
    print("Logistic regression:", {k: round(float(v), 6) for k, v in logit_metrics.items()})


    # ---------------------------------------------------------------- B4 ensembles + CV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def candidate_models():
    """The three untuned models compared in B4."""
    return {
        "Logistic regression": logistic_model(),
        "Random forest": RandomForestClassifier(n_estimators=300, oob_score=True,
                                                random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                 eval_metric="logloss", random_state=42, n_jobs=-1),
    }


def compare_models(train, test):
    """5-fold CV on the training part plus test metrics at threshold 0.5 for every model."""
    X_train, y_train = model_inputs(train), train[TARGET]
    X_test, y_test = model_inputs(test), test[TARGET]
    rows, fitted = {}, {}
    for name, model in candidate_models().items():
        cv = cross_validate(model, X_train, y_train, cv=CV, scoring="roc_auc",
                            return_train_score=True)
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        row = {"train_auc": cv["train_score"].mean(), "cv_auc_mean": cv["test_score"].mean(),
               "cv_auc_std": cv["test_score"].std()}
        row["gap"] = row["train_auc"] - row["cv_auc_mean"]
        row.update(test_metrics(y_test, prob))
        rows[name], fitted[name] = row, model
    return pd.DataFrame(rows).T, fitted


if __name__ == "__main__":
    table, _ = compare_models(train, test)
    print(table.round(4).to_string())


    # ---------------------------------------------------------------- B5 tuning
from scipy.stats import randint, uniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score

TUNING_SCORING = "average_precision"
RF_GRID = {"max_depth": [4, 8, 12], "min_samples_leaf": [1, 5, 20]}
XGB_SPACE = {"max_depth": randint(2, 7), "learning_rate": uniform(0.01, 0.19),
             "n_estimators": randint(100, 501), "subsample": uniform(0.6, 0.4),
             "colsample_bytree": uniform(0.6, 0.4), "min_child_weight": randint(1, 11)}
N_ITER = 20


def tune_models(train, test):
    """Grid search for random forest, random search for XGBoost, both scored on average precision."""
    X_train, y_train = model_inputs(train), train[TARGET]
    X_test, y_test = model_inputs(test), test[TARGET]
    grid = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
                        RF_GRID, scoring=TUNING_SCORING, cv=CV).fit(X_train, y_train)
    rand = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
                              XGB_SPACE, n_iter=N_ITER, scoring=TUNING_SCORING, cv=CV,
                              random_state=42).fit(X_train, y_train)
    logit = logistic_model().fit(X_train, y_train)
    logit_cv = cross_val_score(logistic_model(), X_train, y_train, cv=CV,
                               scoring=TUNING_SCORING).mean()
    candidates = {"Tuned random forest": (grid.best_estimator_, grid.best_score_),
                  "Tuned XGBoost": (rand.best_estimator_, rand.best_score_),
                  "Logistic regression (untuned)": (logit, logit_cv)}
    rows = {}
    for name, (model, cv_score) in candidates.items():
        row = {"cv_avg_precision": cv_score}
        row.update(test_metrics(y_test, model.predict_proba(X_test)[:, 1]))
        rows[name] = row
    table = pd.DataFrame(rows).T
    champion = table.loc[["Tuned random forest", "Tuned XGBoost"], "cv_avg_precision"].astype(float).idxmax()
    return table, grid, rand, champion, candidates[champion][0]


if __name__ == "__main__":
    tune_table, grid, rand, champion_name, champion_model = tune_models(train, test)
    print("Random forest best_params_:", grid.best_params_)
    print("XGBoost best_params_:", {k: round(float(v), 4) if isinstance(v, float) else v
                                    for k, v in rand.best_params_.items()})
    print(tune_table.round(4).to_string())
    print("Champion:", champion_name)


    # ---------------------------------------------------------------- B6 threshold with cost
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
COST_FP, COST_FN = 15, 120


def threshold_table(y_true, prob):
    """Confusion counts, metrics and cost in INR at each threshold."""
    rows = []
    for t in THRESHOLDS:
        m = test_metrics(y_true, prob, threshold=t)
        m["threshold"] = t
        m["cost_inr"] = COST_FP * m["FP"] + COST_FN * m["FN"]
        rows.append(m)
    cols = ["threshold", "TP", "FP", "FN", "TN", "precision", "recall", "f1", "cost_inr"]
    return pd.DataFrame(rows)[cols]

def save_risk_threshold(value, path="src/predict.py"):
    """Update the RISK_THRESHOLD line in src/predict.py and keep the rest of the file."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    lines = [f"RISK_THRESHOLD = {value}" if line.startswith("RISK_THRESHOLD =") else line
             for line in lines]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    champion_prob = champion_model.predict_proba(model_inputs(test))[:, 1]
    th = threshold_table(test[TARGET], champion_prob)
    print(th.round(4).to_string(index=False))
    best = float(th.loc[th["cost_inr"].idxmin(), "threshold"])
    save_risk_threshold(best)
    print("Cheapest threshold:", best, "saved in src/predict.py")


    # ---------------------------------------------------------------- B7 regularization + importance
from sklearn.inspection import permutation_importance

C_VALUE = 0.1


def l1_l2_coefficients(train):
    """Fit L2 and L1 logistic regression with the same C and return both sets of coefficients."""
    X_train, y_train = model_inputs(train), train[TARGET]
    coefs = {}
    for name, l1_ratio in [("L2", 0.0), ("L1", 1.0)]:
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(l1_ratio=l1_ratio, C=C_VALUE, solver="liblinear",
                                                 random_state=42)).fit(X_train, y_train)
        coefs[f"{name} coefficient"] = model[-1].coef_[0]
    table = pd.DataFrame(coefs, index=X_train.columns)
    return table.reindex(table["L2 coefficient"].abs().sort_values(ascending=False).index)


def forest_importance(train, test, top=10):
    """Impurity and permutation importance of the untuned random forest (top features)."""
    X_train, y_train = model_inputs(train), train[TARGET]
    X_test, y_test = model_inputs(test), test[TARGET]
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(X_train, y_train)
    perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                  random_state=42)
    table = pd.DataFrame({"impurity": rf.feature_importances_,
                          "permutation_mean": perm.importances_mean,
                          "permutation_std": perm.importances_std}, index=X_train.columns)
    return table.sort_values("impurity", ascending=False).head(top)


if __name__ == "__main__":
    coef_table = l1_l2_coefficients(train)
    print("L2 zero coefficients:", int((coef_table["L2 coefficient"] == 0).sum()), "of", len(coef_table))
    print("L1 zero coefficients:", int((coef_table["L1 coefficient"] == 0).sum()), "of", len(coef_table))
    print("L1 removes:", list(coef_table.index[coef_table["L1 coefficient"] == 0]))
    print(forest_importance(train, test).round(4).to_string())


    # ---------------------------------------------------------------- B8 fairness by city tier
def fairness_table(test, prob, threshold):
    """Share flagged, recall and precision for Metro and Tier-2 orders at the chosen threshold."""
    df = pd.DataFrame({"tier": test["city_tier"].values, "actual": test[TARGET].values,
                       "flagged": (prob >= threshold).astype(int)})
    rows = {}
    for tier, g in df.groupby("tier"):
        rows[tier] = {"test_orders": len(g), "refunds": int(g["actual"].sum()),
                      "flagged_pct": g["flagged"].mean() * 100,
                      "recall": recall_score(g["actual"], g["flagged"], zero_division=0),
                      "precision": precision_score(g["actual"], g["flagged"], zero_division=0)}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    fair = fairness_table(test, champion_prob, best)
    print(fair.round(4).to_string())
    gap = (fair.loc["Metro"] - fair.loc["Tier-2"]).abs()
    print("Parity gap (flagged %, points):", round(gap["flagged_pct"], 2))
    print("Recall gap:", round(gap["recall"], 4), " Precision gap:", round(gap["precision"], 4))


    # ---------------------------------------------------------------- B9 versioning
import datetime as dt

import joblib

from src.data import to_markdown_table


def save_models(train, test, champion_name, champion_model, threshold):
    """Save v1 (untuned logistic regression) and v2 (champion) and write models/model_registry.md."""
    X_train, y_train = model_inputs(train), train[TARGET]
    X_test, y_test = model_inputs(test), test[TARGET]
    v1 = logistic_model().fit(X_train, y_train)
    today = dt.date.today().isoformat()
    rows = []
    for version, name, model in [("v1", "Logistic regression (untuned)", v1),
                                 ("v2", champion_name, champion_model)]:
        joblib.dump({"model": model, "columns": list(X_train.columns), "name": name},
                    f"models/model_{version}.pkl")
        m = test_metrics(y_test, model.predict_proba(X_test)[:, 1])
        params = model.get_params()
        keys = ["logisticregression__C", "max_depth", "learning_rate", "n_estimators",
                "subsample", "colsample_bytree", "min_child_weight"]
        key_params = ", ".join(f"{k.split('__')[-1]}={round(params[k], 4)}"
                               for k in keys if params.get(k) is not None)
        rows.append({"version": version, "file": f"models/model_{version}.pkl", "model": name,
                     "training data": "orders_model.csv (80% train split)",
                     "key hyperparameters": key_params,
                     "test ROC AUC": round(m["roc_auc"], 4), "test F1 @0.5": round(m["f1"], 4),
                     "date": today})
    registry = pd.DataFrame(rows).set_index("version")
    with open("models/model_registry.md", "w", encoding="utf-8") as f:
        f.write("# Model registry\n\n" + to_markdown_table(registry) + "\n\n"
                f"v2 is served with RISK_THRESHOLD = {threshold} (see src/predict.py).\n")
    return registry


if __name__ == "__main__":
    print(save_models(train, test, champion_name, champion_model, best).to_string())
    from src.predict import refund_risk
    prob, flag = refund_risk(model_inputs(test).head(5))
    print("v2 check on 5 test orders:", prob.round(3), flag)