import sys
from pathlib import Path
from fastapi.testclient import TestClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
from app import app

client = TestClient(app)
OK = {"Pregnancies": 2, "Glucose": 145, "BloodPressure": 85, "SkinThickness": 20,
      "Insulin": 0, "BMI": 32.5, "DiabetesPedigreeFunction": 0.5, "Age": 45}


def test_health():
    assert client.get("/health").status_code == 200


def test_predict():
    body = client.post("/predict", json=OK).json()
    assert body["prediction"] in (0, 1)
    assert 0 <= body["probability"] <= 1


def test_valeur_invalide():
    assert client.post("/predict", json={**OK, "Glucose": -5}).status_code == 422


def test_champ_manquant():
    assert client.post("/predict", json={"Age": 45}).status_code == 422
