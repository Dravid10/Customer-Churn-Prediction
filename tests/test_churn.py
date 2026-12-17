import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import clean  # noqa: E402
from train import OFFER_COST, SAVE_RATE, MONTHS_OF_VALUE, best_threshold, campaign_profit  # noqa: E402


def test_blank_total_charges_become_zero_for_new_customers():
    df = pd.DataFrame({"TotalCharges": [" ", "100.5"], "tenure": [0, 3], "gender": ["Male", "Female"],
                       "Partner": ["Yes", "No"], "Dependents": ["No", "No"], "PhoneService": ["Yes", "Yes"],
                       "PaperlessBilling": ["No", "Yes"], "Churn": ["No", "Yes"]})
    out = clean(df)
    assert out["TotalCharges"].tolist() == [0.0, 100.5]
    assert out["Churn"].tolist() == [0, 1]
    assert out["gender"].tolist() == [0, 1]


def test_campaign_profit():
    y = np.array([1, 0, 1])
    mc = np.array([100.0, 100.0, 50.0])
    flagged = np.array([True, True, False])
    expected = (SAVE_RATE * MONTHS_OF_VALUE * 100 - OFFER_COST) + (-OFFER_COST)
    assert campaign_profit(y, flagged, mc) == pytest.approx(expected)
    assert campaign_profit(y, np.zeros(3, bool), mc) == 0


def test_best_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr, _, profits = best_threshold(y, proba, np.full(5, 80.0))
    assert 0.3 < thr <= 0.8
    assert profits.max() == pytest.approx(2 * (SAVE_RATE * MONTHS_OF_VALUE * 80 - OFFER_COST))


@pytest.mark.skipif(not (ROOT / "models" / "churn_model.joblib").exists(), reason="model not trained")
def test_model_ranks_risky_customer_higher():
    from predict import EXAMPLE, explain, load_model, predict_customer
    bundle = load_model()
    loyal = {**EXAMPLE, "tenure": 60, "Contract": "Two year", "TotalCharges": 60 * 85.0}
    p_new, _ = predict_customer(bundle, EXAMPLE)
    p_loyal, _ = predict_customer(bundle, loyal)
    assert p_new > p_loyal
    assert len(explain(bundle, EXAMPLE)) == 5
