# Customer Churn Prediction & Deployment

## Architecture
CSV data -> cleaning -> feature engineering (`src/features.py`) -> scaling / one-hot ->
4 models with 5-fold CV -> best model saved (`models/`) -> FastAPI (`app/`) and Streamlit dashboard (`dashboard/`)

## Run
    pip install -r requirements.txt
    python src/train.py                      # retrain
    uvicorn app.main:app --reload            # http://127.0.0.1:8000  (API docs: /docs)
    streamlit run dashboard/dashboard.py     # http://localhost:8501

## Deploy (Render)
Push to GitHub, create a Web Service on Render from the repo (Docker runtime).

## Dataset
IBM Telco Customer Churn sample, 7,043 rows:
https://github.com/IBM/telco-customer-churn-on-icp4d

## Outputs
Metrics and charts are in `reports/`; see `reports/Project_Report.pdf`.

## Screenshots
Add your own to `screenshots/`.
