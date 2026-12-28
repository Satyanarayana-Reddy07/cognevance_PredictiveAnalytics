"""FastAPI service: GET / (web form), POST /predict, GET /health."""
import sys
from pathlib import Path
from typing import Literal
import joblib, pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
model = joblib.load(ROOT / "models/churn_model.joblib")
app = FastAPI(title="Churn Prediction API")
YN = Literal["Yes", "No"]
NetSvc = Literal["Yes", "No", "No internet service"]

class Customer(BaseModel):
    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: Literal[0, 1] = 0
    Partner: YN = "No"
    Dependents: YN = "No"
    tenure: int = Field(5, ge=0, le=100)
    PhoneService: YN = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: NetSvc = "No"
    OnlineBackup: NetSvc = "No"
    DeviceProtection: NetSvc = "No"
    TechSupport: NetSvc = "No"
    StreamingTV: NetSvc = "No"
    StreamingMovies: NetSvc = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: YN = "Yes"
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)",
                           "Credit card (automatic)"] = "Electronic check"
    MonthlyCharges: float = Field(80, ge=0)
    TotalCharges: float = Field(400, ge=0)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(c: Customer):
    p = float(model.predict_proba(pd.DataFrame([c.model_dump()]))[0, 1])
    risk = "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"
    return {"churn_probability": round(p, 4), "risk": risk}

@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "app/index.html").read_text()
