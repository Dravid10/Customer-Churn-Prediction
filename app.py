"""Churn risk calculator.   streamlit run app.py"""

import json
from pathlib import Path

import streamlit as st

from predict import EXAMPLE, MODEL_PATH, explain, predict_customer

ROOT = Path(__file__).parent
st.set_page_config(page_title="Churn Risk", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Risk")

if not MODEL_PATH.exists():
    st.error("Run `python train.py` first.")
    st.stop()


@st.cache_resource
def get_bundle():
    import joblib
    return joblib.load(MODEL_PATH)


bundle = get_bundle()
yn = ["No", "Yes"]

with st.sidebar:
    st.header("Customer")
    c = {}
    c["tenure"] = st.slider("Tenure (months)", 0, 72, EXAMPLE["tenure"])
    c["Contract"] = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    c["InternetService"] = st.selectbox("Internet", ["Fiber optic", "DSL", "No"])
    c["MonthlyCharges"] = st.number_input("Monthly charges ($)", 18.0, 120.0, EXAMPLE["MonthlyCharges"])
    c["PaymentMethod"] = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                         "Bank transfer (automatic)", "Credit card (automatic)"])
    c["PaperlessBilling"] = st.radio("Paperless billing", yn, index=1, horizontal=True)
    internet = c["InternetService"] != "No"
    for col, label in [("OnlineSecurity", "Online security"), ("TechSupport", "Tech support"),
                       ("OnlineBackup", "Online backup"), ("DeviceProtection", "Device protection"),
                       ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies")]:
        c[col] = st.radio(label, yn, horizontal=True) if internet else "No internet service"
    c["PhoneService"] = st.radio("Phone service", yn, index=1, horizontal=True)
    c["MultipleLines"] = (st.radio("Multiple lines", yn, horizontal=True)
                          if c["PhoneService"] == "Yes" else "No phone service")
    c["SeniorCitizen"] = int(st.checkbox("Senior citizen"))
    c["Partner"] = st.radio("Partner", yn, horizontal=True)
    c["Dependents"] = st.radio("Dependents", yn, horizontal=True)
    c["gender"] = st.radio("Gender", ["Female", "Male"], horizontal=True)
    c["TotalCharges"] = c["tenure"] * c["MonthlyCharges"]

p, flagged = predict_customer(bundle, c)
col1, col2 = st.columns([1, 2])
with col1:
    st.metric("Churn probability", f"{p:.0%}")
    st.progress(min(p, 1.0))
    if flagged:
        st.error(f"Above the {bundle['threshold']:.2f} threshold → **send retention offer**")
    else:
        st.success(f"Below the {bundle['threshold']:.2f} threshold → no action needed")
with col2:
    st.subheader("Biggest factors for this customer")
    for feat, v in explain(bundle, c, top=6):
        arrow = "🔺 raises" if v > 0 else "🔻 lowers"
        st.write(f"{arrow} risk: **{feat}** ({v:+.2f} log-odds)")

m = ROOT / "metrics.json"
if m.exists():
    metrics = json.loads(m.read_text())
    st.divider()
    st.caption(f"Model: {metrics['model']} · test ROC-AUC {metrics['test_roc_auc']} · "
               f"threshold chosen to maximise retention-campaign profit")
