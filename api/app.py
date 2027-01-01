"""API FastAPI : /health, /predict et une petite page de saisie."""
import json
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

MODEL_DIR = Path(__file__).with_name("model")
try:
    model = joblib.load(MODEL_DIR / "model.joblib")
    info = json.loads((MODEL_DIR / "info.json").read_text())
except FileNotFoundError:
    model, info = None, {}

app = FastAPI(title="Diabetes Risk API")


class Patient(BaseModel):
    """0 = mesure inconnue pour Glucose, BloodPressure, SkinThickness, Insulin et BMI."""
    model_config = ConfigDict(extra="forbid")
    Pregnancies: int = Field(ge=0, le=20)
    Glucose: float = Field(ge=0, le=300)
    BloodPressure: float = Field(ge=0, le=200)
    SkinThickness: float = Field(ge=0, le=100)
    Insulin: float = Field(ge=0, le=900)
    BMI: float = Field(ge=0, le=80)
    DiabetesPedigreeFunction: float = Field(ge=0, le=3)
    Age: int = Field(ge=21, le=100)


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(503, "Modèle absent")
    return {"status": "ok", "model": info}


@app.post("/predict")
def predict(p: Patient):
    if model is None:
        raise HTTPException(503, "Modèle absent")
    proba = float(model.predict_proba(pd.DataFrame([p.model_dump()]).astype(float))[0, 1])
    return {"prediction": int(proba >= 0.5), "probability": round(proba, 4),
            "warning": "Estimation statistique, pas un diagnostic médical."}


@app.get("/", response_class=HTMLResponse)
def page():
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")
