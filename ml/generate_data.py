"""Create a synthetic SQLite customer database: python -m ml.generate_data  (optional: rebuilds data/customers.csv)"""
import os, sqlite3
import numpy as np, pandas as pd
from ml.common import DATA

rng = np.random.default_rng(42)
N = 3000
contract = rng.choice(["month-to-month", "one-year", "two-year"], N, p=[.55, .23, .22])
c = pd.Series(contract)
tenure = np.where(c == "month-to-month", rng.gamma(2, 7, N), np.where(c == "one-year", rng.uniform(6, 46, N), rng.uniform(14, 70, N))).round().clip(1, 72).astype(int)
fiber = rng.random(N) < .45
internet = np.where(fiber, "fiber", np.where(rng.random(N) < .85, "dsl", "none"))
monthly = (35 + fiber * 32 + rng.normal(0, 12, N)).clip(20, 140).round(2)
tickets = np.clip(np.abs(rng.normal(0, 1.6, N)) + (rng.random(N) < .15) * 3, 0, 15).round().astype(int)
usage = np.clip(70 - tickets * 4 + rng.normal(0, 16, N), 5, 100).round(1)
late = np.clip(np.abs(rng.normal(0, 1.1, N)), 0, 8).round().astype(int)
autopay = (rng.random(N) < .55).astype(int)
month = rng.integers(1, 13, N)
z = (-1.3 + 1.3 * (c == "month-to-month") - 1.4 * (c == "two-year") - .045 * tenure + .028 * (monthly - 65) + .28 * tickets
     - .02 * (usage - 60) + .3 * late + .4 * fiber - .5 * autopay + .04 * month + rng.normal(0, .5, N))
churned = (rng.random(N) < 1 / (1 + np.exp(-z))).astype(int)
ids = [f"C-{10000 + i}" for i in range(N)]
monthly = pd.Series(monthly).mask(rng.random(N) < .02)  # simulate missing values

os.makedirs(os.path.dirname(DATA) or ".", exist_ok=True)
pd.DataFrame(dict(customer_id=ids, tenure=tenure, contract=contract, internet_service=internet, autopay=autopay, signup_month=month,
                  monthly_charges=monthly, tickets_90d=tickets, usage_score=usage, late_payments=late, churned=churned)).to_csv(DATA, index=False)
print(f"Wrote {N} customers to {DATA}; churn rate {churned.mean():.1%}")
