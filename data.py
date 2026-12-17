import urllib.request
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "telco_churn.csv"
URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY = ["SeniorCitizen", "gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
CATEGORICAL = ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
               "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
               "Contract", "PaymentMethod"]
TARGET = "Churn"


def download():
    DATA_PATH.parent.mkdir(exist_ok=True)
    if not DATA_PATH.exists():
        print("downloading Telco churn dataset...")
        urllib.request.urlretrieve(URL, DATA_PATH)


def clean(df):
    df = df.copy()
    # TotalCharges is read as text because 11 rows have " " in it. All of them
    # have tenure 0 - brand new customers who haven't been billed yet - so 0
    # is the correct value, not the mean.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df["gender"] = (df["gender"] == "Female").astype(int)
    for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[col] = (df[col] == "Yes").astype(int)
    if TARGET in df:
        df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def load(path=DATA_PATH):
    if not Path(path).exists():
        download()
    df = clean(pd.read_csv(path))
    return df.drop(columns=["customerID"])
