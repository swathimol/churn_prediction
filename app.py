"""FastAPI service for bank fraud detection."""
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

artifact = joblib.load("model.pkl")
model = artifact["model"]
FEATURES = artifact["features"]

app = FastAPI(title="Bank Fraud Detection API", version="1.0")


class Transaction(BaseModel):
    amount: float = Field(..., ge=0, examples=[950.0])
    hour: int = Field(..., ge=0, le=23, examples=[2])
    distance_from_home_km: float = Field(..., ge=0, examples=[420.0])
    is_foreign: int = Field(..., ge=0, le=1, examples=[1])
    txn_last_24h: int = Field(..., ge=0, examples=[6])
    account_age_days: int = Field(..., ge=0, examples=[30])
    is_online: int = Field(..., ge=0, le=1, examples=[1])


@app.get("/")
def home():
    return {"message": "Fraud Detection API is running. Open /docs to try it."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(txn: Transaction):
    row = pd.DataFrame([txn.model_dump()])[FEATURES]
    prob = float(model.predict_proba(row)[0][1])
    return {
        "fraud_probability": round(prob, 4),
        "prediction": "FRAUD" if prob >= 0.5 else "NOT FRAUD",
    }
