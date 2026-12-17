"""Churn model: compare models, pick a decision threshold that maximises the
profit of a retention campaign, evaluate on a held-out test set.

    python train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import BINARY, CATEGORICAL, NUMERIC, TARGET, load

ROOT = Path(__file__).parent
SEED = 42

# --- business assumptions for the retention campaign (made up but plausible) ---
OFFER_COST = 50          # $ per customer we contact (discount / call centre time)
SAVE_RATE = 0.40         # share of would-be churners the offer convinces to stay
MONTHS_OF_VALUE = 12     # a saved customer is worth 12 more months of their bill


def campaign_profit(y_true, flagged, monthly_charges):
    """Profit of contacting the `flagged` customers vs doing nothing."""
    y_true, flagged, mc = map(np.asarray, (y_true, flagged, monthly_charges))
    saved_value = SAVE_RATE * MONTHS_OF_VALUE * mc
    return float(np.sum(flagged * (y_true * saved_value - OFFER_COST)))


def best_threshold(y_true, proba, monthly_charges):
    thresholds = np.linspace(0.05, 0.95, 91)
    profits = [campaign_profit(y_true, proba >= t, monthly_charges) for t in thresholds]
    return float(thresholds[int(np.argmax(profits))]), thresholds, np.array(profits)


def build_preprocessor(scale=True):
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUMERIC),
        ("bin", "passthrough", BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
    ])


def candidates():
    return {
        "logistic_regression": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(C=0.5, max_iter=2000))]),
        "random_forest": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=SEED))]),
        "gradient_boosting": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                                   random_state=SEED))]),
    }


def main():
    df = load()
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    print(f"{len(df)} customers, churn rate {y.mean():.1%}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof, cv_results = {}, {}
    for name, model in candidates().items():
        oof[name] = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_results[name] = {"roc_auc": roc_auc_score(y_train, oof[name]),
                            "pr_auc": average_precision_score(y_train, oof[name])}
        print(f"  {name:<20} CV ROC-AUC {cv_results[name]['roc_auc']:.4f}   PR-AUC {cv_results[name]['pr_auc']:.4f}")

    best = max(cv_results, key=lambda k: cv_results[k]["roc_auc"])
    print(f"\nbest by CV ROC-AUC: {best}")

    # threshold picked on out-of-fold predictions -> no peeking at the test set
    thr, thresholds, profits = best_threshold(y_train, oof[best], X_train["MonthlyCharges"])
    print(f"profit-maximising threshold (from CV): {thr:.2f}")

    model = candidates()[best].fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    mc = X_test["MonthlyCharges"]
    scenarios = {
        "contact nobody": np.zeros(len(y_test), bool),
        "contact everybody": np.ones(len(y_test), bool),
        "model @ 0.50": proba >= 0.5,
        f"model @ {thr:.2f}": proba >= thr,
    }
    profit_table = {}
    print("\ntest set campaign profit:")
    for name, flagged in scenarios.items():
        p = campaign_profit(y_test, flagged, mc)
        recall = (flagged & (y_test == 1)).sum() / (y_test == 1).sum()
        profit_table[name] = {"profit": round(p), "contacted": int(flagged.sum()), "churners_caught": round(float(recall), 3)}
        print(f"  {name:<20} profit ${p:>9,.0f}   contacted {flagged.sum():>4}   churners caught {recall:.1%}")

    print("\n" + classification_report(y_test, proba >= thr, target_names=["stays", "churns"], digits=3))

    metrics = {
        "model": best,
        "cv": {k: {m: round(v, 4) for m, v in r.items()} for k, r in cv_results.items()},
        "test_roc_auc": round(roc_auc_score(y_test, proba), 4),
        "test_pr_auc": round(average_precision_score(y_test, proba), 4),
        "threshold": round(thr, 2),
        "assumptions": {"offer_cost": OFFER_COST, "save_rate": SAVE_RATE, "months_of_value": MONTHS_OF_VALUE},
        "test_profit": profit_table,
    }
    print(f"test ROC-AUC {metrics['test_roc_auc']}  PR-AUC {metrics['test_pr_auc']}")

    make_plots(model, best, y_test, proba, thresholds, profits, thr)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": thr}, ROOT / "models" / "churn_model.joblib")
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("saved model + metrics.json")


def make_plots(model, name, y_test, proba, thresholds, profits, thr):
    img = ROOT / "images"
    img.mkdir(exist_ok=True)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    fpr, tpr, _ = roc_curve(y_test, proba)
    a1.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, proba):.3f}")
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a1.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC curve (test)")
    a1.legend()
    prec, rec, _ = precision_recall_curve(y_test, proba)
    a2.plot(rec, prec, label=f"AP = {average_precision_score(y_test, proba):.3f}")
    a2.axhline(y_test.mean(), color="k", ls="--", lw=0.8, label="no-skill")
    a2.set(xlabel="recall", ylabel="precision", title="Precision-recall curve (test)")
    a2.legend()
    fig.tight_layout()
    fig.savefig(img / "roc_pr_curves.png", dpi=120)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(thresholds, profits / 1000)
    ax.axvline(thr, color="r", ls="--", label=f"chosen threshold {thr:.2f}")
    ax.axvline(0.5, color="gray", ls=":", label="default 0.5")
    ax.set(xlabel="decision threshold", ylabel="campaign profit ($1000s)",
           title="Profit vs threshold (cross-validated, train set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(img / "profit_vs_threshold.png", dpi=120)

    if name == "logistic_regression":
        clf = model.named_steps["clf"]
        names = model.named_steps["prep"].get_feature_names_out()
        coefs = pd.Series(clf.coef_[0], index=[n.split("__", 1)[1] for n in names]).sort_values()
        top = pd.concat([coefs.head(8), coefs.tail(8)])
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.barh(top.index, top.values, color=["#4a7ebb" if v < 0 else "#d9534f" for v in top.values])
        ax.set(xlabel="coefficient (log-odds)", title="What drives churn (red = more likely to leave)")
        fig.tight_layout()
        fig.savefig(img / "churn_drivers.png", dpi=120)
    plt.close("all")


if __name__ == "__main__":
    main()
