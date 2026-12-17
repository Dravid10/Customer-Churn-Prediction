"""Scoring helpers used by the app (and usable on their own).

    python predict.py            # scores a few example customers
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data import clean

MODEL_PATH = Path(__file__).parent / "models" / "churn_model.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise SystemExit("model not found - run `python train.py` first")
    return joblib.load(MODEL_PATH)


def predict_customer(bundle, customer: dict):
    """Returns (churn probability, flagged for retention offer?)."""
    X = clean(pd.DataFrame([customer]))
    p = float(bundle["model"].predict_proba(X)[0, 1])
    return p, p >= bundle["threshold"]


def explain(bundle, customer: dict, top=5):
    """For logistic regression: each feature's contribution to the log-odds
    (coefficient x transformed value). Positive = pushes towards churn."""
    model = bundle["model"]
    clf = model.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return []
    x = model.named_steps["prep"].transform(clean(pd.DataFrame([customer])))
    x = np.asarray(x.todense() if hasattr(x, "todense") else x)[0]
    names = [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
    contrib = pd.Series(clf.coef_[0] * x, index=names)
    contrib = contrib[contrib != 0]
    return list(contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:top].items())


EXAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0, "TotalCharges": 170.0,
}

if __name__ == "__main__":
    bundle = load_model()
    loyal = {**EXAMPLE, "tenure": 60, "Contract": "Two year", "InternetService": "DSL",
             "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 60.0, "TotalCharges": 3600.0,
             "OnlineSecurity": "Yes", "TechSupport": "Yes", "Partner": "Yes"}
    for name, c in [("new fiber customer, month-to-month", EXAMPLE), ("5-year customer, 2-year contract", loyal)]:
        p, flag = predict_customer(bundle, c)
        print(f"{name}: churn probability {p:.1%} -> {'SEND OFFER' if flag else 'no action'}")
        for feat, v in explain(bundle, c, top=3):
            print(f"    {feat:<35} {v:+.2f}")
