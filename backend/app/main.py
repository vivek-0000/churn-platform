import hmac, io, json, os, threading
from contextlib import asynccontextmanager
import joblib, numpy as np, pandas as pd, shap
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from ml import train
from ml.common import DATA, FEATURES, METRICS, MODEL, REQUIRED, add_features, load_frame, normalize, shap_values
from .schemas import Customer

HIGH = float(os.getenv("HIGH_RISK_THRESHOLD", 0.6))
ACTIONS = {
    "High-value at risk": "Assign a CSM call and a tailored retention offer within 48 hours.",
    "Likely to churn": "Send an automated win-back offer with a contract-upgrade discount.",
    "New and fragile": "Run an onboarding check-in and the first-90-days success playbook.",
    "Watchlist": "Monitor usage and follow up on open support tickets.",
    "Loyal core": "Offer upsell and referral programs with low-touch communication.",
}
S = {}


def segment(monthly, tenure, p):
    if p >= HIGH: return "High-value at risk" if monthly >= 70 else "Likely to churn"
    if tenure <= 6 and p >= .35: return "New and fragile"
    return "Loyal core" if p < .25 else "Watchlist"


def explain(rows: pd.DataFrame, k=5):
    pre = S["pipe"].named_steps["pre"]
    sv = shap_values(S["expl"], pre.transform(rows[FEATURES]))[0]
    return [{"feature": S["names"][i], "shap": round(float(sv[i]), 3),
             "direction": "increases_risk" if sv[i] > 0 else "decreases_risk"} for i in np.argsort(-np.abs(sv))[:k]]


LOCK = threading.Lock()


def load_state():
    art = joblib.load(MODEL)
    S.update(pipe=art["pipeline"], names=art["names"], expl=shap.Explainer(art["pipeline"].named_steps["clf"], art["background"]))
    df = load_frame()
    df["p"] = S["pipe"].predict_proba(df[FEATURES])[:, 1]
    df["segment"] = [segment(m, t, p) for m, t, p in zip(df.monthly_charges, df.tenure, df.p)]
    S["df"] = df


@asynccontextmanager
async def lifespan(app):
    if not os.path.exists(MODEL):
        train.run()  # first run: train on data/customers.csv automatically
    load_state()
    yield


app = FastAPI(title="ChurnSight API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "*").split(","), allow_methods=["*"], allow_headers=["*"])
js = lambda d: json.loads(d.to_json(orient="records"))


@app.get("/api/health")
def health(): return {"status": "ok", "customers": len(S["df"])}


@app.get("/api/overview")
def overview():
    d = S["df"]; hi = d[d.p >= HIGH]
    trend = d.groupby("month").agg(observed=("churned", "mean"), predicted=("p", "mean")).round(4).reset_index()
    contract = d.groupby("contract")["churned"].mean().round(4).reset_index()
    return {"kpis": {"customers": len(d), "churn_rate": round(d.churned.mean(), 4), "high_risk": len(hi),
                     "revenue_at_risk": round(hi.monthly_charges.sum())}, "trend": js(trend), "contract": js(contract)}


@app.get("/api/segments")
def segments():
    g = S["df"].groupby("segment").agg(customers=("p", "size"), churn=("churned", "mean"), monthly=("monthly_charges", "mean"), risk=("p", "mean")).round(3).reset_index()
    g["action"] = g["segment"].map(ACTIONS)
    return js(g)


@app.get("/api/customers")
def customers(q: str = "", segment: str = "", limit: int = 15):
    d = S["df"]
    if q: d = d[d.customer_id.str.contains(q, case=False)]
    if segment: d = d[d.segment == segment]
    cols = ["customer_id", "segment", "tenure", "monthly_charges", "contract", "p"]
    return js(d.sort_values("p", ascending=False).head(min(limit, 100))[cols])


@app.get("/api/customers/{cid}/explain")
def customer_explain(cid: str):
    r = S["df"][S["df"].customer_id == cid]
    if r.empty: raise HTTPException(404, "Customer not found")
    return {"customer_id": cid, "churn_probability": round(float(r.p.iloc[0]), 4), "segment": r.segment.iloc[0], "top_drivers": explain(r, 8)}


@app.get("/api/model")
def model_info(): return json.load(open(METRICS))


@app.post("/api/predict")
def predict(c: Customer):
    row = add_features(pd.DataFrame([c.model_dump()]))
    p = float(S["pipe"].predict_proba(row[FEATURES])[0, 1])
    seg = segment(c.monthly_charges, c.tenure, p)
    return {"churn_probability": round(p, 4), "prediction": "churn" if p >= .5 else "retain",
            "risk_tier": "high" if p >= HIGH else "medium" if p >= .3 else "low", "segment": seg,
            "top_drivers": explain(row), "recommended_action": ACTIONS[seg]}


@app.post("/api/upload")
def upload(file: UploadFile = File(...), x_upload_password: str = Header(default="")):
    pw = os.getenv("UPLOAD_PASSWORD", "")
    if pw and not hmac.compare_digest(x_upload_password, pw): raise HTTPException(401, "Upload password required or incorrect.")
    raw = file.file.read()
    try: new = normalize(pd.read_csv(io.BytesIO(raw)))
    except Exception: raise HTTPException(422, "File is not a readable CSV.")
    missing = [c for c in REQUIRED if c not in new.columns]
    if missing: raise HTTPException(422, "Missing required columns: " + ", ".join(missing))
    y = new["churned"].dropna()
    if len(new) < 200 or y.nunique() < 2 or y.value_counts().min() < 20:
        raise HTTPException(422, "Need at least 200 rows with 20+ customers in each churned class (0 and 1).")
    if not LOCK.acquire(blocking=False): raise HTTPException(409, "A training run is already in progress.")
    old = open(DATA, "rb").read() if os.path.exists(DATA) else None
    try:
        open(DATA, "wb").write(raw)
        info = train.run(); load_state()
        return {"message": "Dataset loaded and model retrained.", **info}
    except Exception as e:
        if old is not None: open(DATA, "wb").write(old)
        raise HTTPException(500, f"Training failed: {e}")
    finally: LOCK.release()


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
