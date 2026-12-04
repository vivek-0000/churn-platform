# ChurnSight

A customer churn prediction project. It takes a CSV of customer data, trains a few machine learning models to guess who is likely to leave, explains why, and shows everything on a dashboard in the browser.

I built it to practice the full path of a data project: cleaning data, training models, explaining them, and putting them behind an API that a website can use.

## What it does

- Shows overall numbers: how many customers, churn rate, how many are high risk, and how much monthly revenue is sitting with those high-risk customers
- Draws the churn trend by month (what actually happened vs. what the model predicted) and churn by contract type
- Lists the riskiest customers, with search and a segment filter
- Click any customer to see why the model gave them that score (SHAP chart)
- Groups customers into five segments, each with a suggested action
- Compares three models on a Model lab page and shows which features matter most
- Has a Predict page where you type in a customer's details and get a churn probability back
- Lets you upload your own CSV from the website, which retrains the models on it

## Technologies

| Part | What I used |
|---|---|
| Language | Python 3 |
| Data handling | Pandas, NumPy |
| SQL | SQLite (through Python's `sqlite3`) |
| Machine learning | Scikit-learn |
| Explaining the model | SHAP |
| Backend / API | FastAPI, Pydantic, Uvicorn |
| Frontend | Plain HTML, CSS and JavaScript, Chart.js for the charts |
| Config | python-dotenv (`.env` file) |
| Deployment | Docker, Render |

## Folder structure

```
churn-platform/
├── data/customers.csv      the dataset
├── sql/                    features.sql (used by the code) and eda.sql (for exploring)
├── ml/
│   ├── common.py           loading, cleaning, feature engineering
│   ├── generate_data.py    script that made the dataset
│   └── train.py            model comparison, training, SHAP
├── backend/app/
│   ├── main.py             FastAPI routes
│   └── schemas.py          input validation for /predict
├── frontend/               index.html, style.css, app.js
├── models/                 saved model and metrics (created when you train)
├── .env.example            settings template
├── Dockerfile, render.yaml deployment files
└── requirements.txt
```

## Where the data comes from

The dataset is **fake**. There is no real company behind it. I wrote `ml/generate_data.py`, which uses NumPy random numbers to create 3,000 customers with tenure, contract type, internet service, monthly charges, support tickets, usage score, late payments, autopay and signup month.

For the churn label I wrote a formula myself. It raises the chance of churn for month-to-month contracts, high bills, many support tickets and late payments, and lowers it for long tenure, high usage, two-year contracts and autopay. Then each customer's outcome is picked randomly using that chance. I also blanked out about 2% of the monthly charges so the cleaning step has something real to fix.

Because of this, the models are mostly finding the formula I wrote, so the scores look cleaner than they would on real data. If you want real results, upload a real churn CSV (the IBM Telco dataset on Kaggle is a common one, though you need to rename its columns to match).

Columns the CSV needs:

```
customer_id, tenure, contract, internet_service, autopay,
monthly_charges, tickets_90d, usage_score, late_payments, churned
```
`signup_month` is optional. `churned` must be 0/1 (or yes/no).

## How it works

**1. Loading and cleaning (`ml/common.py`)**
The CSV is read with Pandas, then loaded into an in-memory SQLite table. `sql/features.sql` pulls out the rows I want and drops rows with missing key values. After that Pandas removes duplicate IDs, fills missing monthly charges with the median, and clips outliers.

**2. Feature engineering**
Two extra columns are added: `charge_to_tenure` (monthly charge divided by tenure + 1) and `high_tickets` (1 if the customer had 3 or more tickets). Numbers are scaled with `StandardScaler` and text columns are one-hot encoded.

**3. Training (`ml/train.py`)**
The data is split 80/20 with stratification, so both parts keep the same churn ratio. On the 80% I run 5-fold stratified cross validation for three models: Logistic Regression, Random Forest and Gradient Boosting. For each one I record ROC-AUC, PR-AUC, precision, recall and F1. I used more than accuracy because most customers do not churn, so a model that says "nobody leaves" would still look accurate.

The model with the best ROC-AUC is refit on the 80% and tested once on the 20% holdout. The pipeline is saved to `models/churn_model.joblib` and the numbers to `models/metrics.json`.

**4. Explaining with SHAP**
SHAP gives each feature a value for each prediction. Positive pushes the churn risk up, negative pushes it down. The Model lab page shows the average size of these values over the holdout set. Clicking a customer shows their own values.

**5. Segments**
These are simple rules on the predicted risk `p`:

- p of 0.6 or more and monthly charges of 70 or more: High-value at risk
- p of 0.6 or more otherwise: Likely to churn
- Tenure of 6 months or less and p of 0.35 or more: New and fragile
- p under 0.25: Loyal core
- Everything else: Watchlist

**6. API and website**
FastAPI loads the saved model when it starts, scores every customer once, and keeps the results in memory. The same server also serves the frontend, so the website and the API run from one command. The JavaScript calls the API with `fetch` and draws the charts.

| Endpoint | What it does |
|---|---|
| `GET /api/health` | Is the server up, how many customers |
| `GET /api/overview` | KPIs, monthly trend, churn by contract |
| `GET /api/segments` | Segment stats and actions |
| `GET /api/customers` | Risk list, optional `q` and `segment` |
| `GET /api/customers/{id}/explain` | SHAP drivers for one customer |
| `GET /api/model` | Model comparison and feature importance |
| `POST /api/predict` | Score a new customer |
| `POST /api/upload` | Upload a CSV and retrain |

`/predict` checks the input with Pydantic (for example tenure must be 0 to 120), so bad values get a 422 error instead of a wrong prediction. Open `/docs` on the running server to try every endpoint.


## Using the website

1. **Overview**: read the numbers, then click a row in the table to see the SHAP explanation under it.
2. **Segments**: see who is in each group and what to do about them.
3. **Model lab**: compare the models and see the top churn drivers.
4. **Predict**: fill in the form and press the button to see the probability, the risk level and the main reasons.
5. **Upload CSV** (top right): choose a file. Wait while it retrains, then the pages refresh with your data. If the file is missing columns or is too small you get an error message and nothing changes.

## Settings (`.env`)

| Name | Meaning |
|---|---|
| `DATA_PATH` | Where the CSV is |
| `MODEL_PATH`, `METRICS_PATH` | Where the trained model and metrics are saved |
| `HIGH_RISK_THRESHOLD` | Probability that counts as high risk (default 0.6) |
| `CORS_ORIGINS` | Allowed websites, comma separated |
| `UPLOAD_PASSWORD` | If set, uploads need this password |

`.env` is in `.gitignore` so passwords never go to GitHub.

## Deploying

I used Render with the Dockerfile. The model is trained while the image builds, so the server starts fast.

## Known problems and limits

- The data is synthetic, so the accuracy numbers do not say anything about real customers.
- On Render's free plan the disk resets on restart. An uploaded CSV and the retrained model are lost, and the app goes back to the original data.
- The free plan has 512 MB of memory, which may be too little for retraining with Random Forest and SHAP.
- The Predict form only offers the original contract and internet values (`month-to-month`, `one-year`, `two-year`, `dsl`, `fiber`, `none`). A CSV with other category names trains fine, but those values would not pass `/predict` validation.
- The 0.5 cut-off for prediction and the segment rules are fixed in the code, not tuned.
- There are no automated tests yet.

## Things I would add next

- Tests for the API and the cleaning code
- A threshold slider that shows the cost of contacting customers vs. the revenue saved
- Hyperparameter tuning instead of default settings
- A database instead of a CSV file, so data survives restarts
- Login for the dashboard
