# ChurnSight: Customer Intelligence and Churn Prediction Platform

Python · Pandas · SQL (SQLite) · Scikit-learn · SHAP · FastAPI · Chart.js

```
churn-platform/
├── ml/            # data generation, cleaning, features, training, SHAP
├── sql/           # feature query + EDA queries
├── backend/app/   # FastAPI service (schemas.py, main.py)
├── frontend/      # dashboard (served by FastAPI at /)
├── data/ models/  # generated artifacts (git-ignored)
├── .env           # local config (git-ignored); copy from .env.example
└── .vscode/       # debug config
```

## Run in VS Code (from the project root)
```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.app.main:app --reload
```
On first start the API trains on `data/customers.csv` automatically (about a minute). `python -m ml.train` also works on its own.
Use the **Upload CSV** button in the dashboard to load your own data; the models retrain and every tab refreshes.
Open http://localhost:8000 (dashboard) or http://localhost:8000/docs (Swagger).

## API
`POST /api/upload` (CSV) · `GET /api/health` · `/api/overview` · `/api/segments` · `/api/customers?q=&segment=` · `/api/customers/{id}/explain` · `/api/model` · `POST /api/predict`

## Pipeline
1. CSV loaded into SQLite and filtered with `sql/features.sql`, then Pandas cleaning (dedupe, impute, clip) and feature engineering.
2. Logistic Regression, Random Forest and Gradient Boosting compared with 5-fold stratified CV (ROC-AUC, PR-AUC, precision, recall, F1); best model evaluated on a stratified holdout.
3. SHAP explains global drivers and every individual prediction.
4. FastAPI validates input with Pydantic and returns probability, risk tier, segment, drivers and an action.

## Deploy (Render, free tier)
1. `git init && git add . && git commit -m "ChurnSight"` then push to a new GitHub repo (`.env` is git-ignored).
2. On render.com: **New → Blueprint** (or Web Service → Docker), select the repo. `render.yaml` and the `Dockerfile` do the rest.
3. Set the `UPLOAD_PASSWORD` environment variable so only you can upload and retrain.
4. Open the `onrender.com` URL once the build finishes (the model is trained during the build).

Notes: free-tier disks are ephemeral, so an uploaded CSV and retrained model reset on restart or redeploy. Use a persistent disk or a paid plan if you need them to stick. Free instances have 512 MB RAM and sleep when idle; the first request after a nap is slow.
