"""Seuils minimaux de qualité du modèle exporté."""
import sys
from pathlib import Path
import joblib
from sklearn.metrics import recall_score, roc_auc_score
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from common import load_data


def test_qualite_modele():
    model = joblib.load(ROOT / "api" / "model" / "model.joblib")
    _, X_test, _, y_test = load_data()
    assert roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) >= 0.75
    assert recall_score(y_test, model.predict(X_test)) >= 0.60
