import os, sqlite3
import numpy as np, pandas as pd
from dotenv import load_dotenv

load_dotenv()
DATA = os.getenv("DATA_PATH", "data/customers.csv")
MODEL = os.getenv("MODEL_PATH", "models/churn_model.joblib")
METRICS = os.getenv("METRICS_PATH", "models/metrics.json")
NUM = ["tenure", "monthly_charges", "tickets_90d", "usage_score", "late_payments", "charge_to_tenure", "high_tickets"]
CAT = ["contract", "internet_service", "autopay"]
FEATURES = NUM + CAT


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["charge_to_tenure"] = df["monthly_charges"] / (df["tenure"] + 1)
    df["high_tickets"] = (df["tickets_90d"] >= 3).astype(int)
    df["autopay"] = df["autopay"].astype(str)
    return df


REQUIRED = ["customer_id", "tenure", "contract", "internet_service", "autopay", "monthly_charges",
            "tickets_90d", "usage_score", "late_payments", "churned"]
_BIN = {"1": 1, "yes": 1, "true": 1, "y": 1, "0": 0, "no": 0, "false": 0, "n": 0}


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Accept common CSV variants: Yes/No flags, mixed-case categories, 'month' column name."""
    df = df.rename(columns={"month": "signup_month"}).copy()
    if "signup_month" not in df: df["signup_month"] = 1
    for c in ("autopay", "churned"):
        if c in df: df[c] = df[c].astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True).map(_BIN)
    for c in ("contract", "internet_service"):
        if c in df: df[c] = df[c].astype(str).str.strip().str.lower()
    return df


def load_frame() -> pd.DataFrame:
    """CSV -> in-memory SQLite -> SQL feature query -> Pandas cleaning and features."""
    with sqlite3.connect(":memory:") as con, open("sql/features.sql") as f:
        normalize(pd.read_csv(DATA)).to_sql("customers", con, index=False)
        df = pd.read_sql(f.read(), con)
    df = df.drop_duplicates("customer_id")
    df["autopay"] = df["autopay"].fillna(0).astype(int)
    df["monthly_charges"] = df["monthly_charges"].fillna(df["monthly_charges"].median()).clip(0, 300)
    df["usage_score"] = df["usage_score"].clip(0, 100)
    return add_features(df)


def shap_values(explainer, X):
    try:
        v = explainer(X, check_additivity=False).values
    except TypeError:
        v = explainer(X).values
    return v[:, :, 1] if v.ndim == 3 else v
