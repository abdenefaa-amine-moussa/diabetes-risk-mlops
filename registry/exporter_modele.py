"""Exporte le modèle champion vers api/model."""
import json
import sys
from pathlib import Path
import joblib
import mlflow
from mlflow import MlflowClient
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from common import setup_mlflow

setup_mlflow()
model = mlflow.sklearn.load_model("models:/diabetes-risk@champion")
version = MlflowClient().get_model_version_by_alias("diabetes-risk", "champion").version
out = ROOT / "api" / "model"
out.mkdir(parents=True, exist_ok=True)
joblib.dump(model, out / "model.joblib")
(out / "info.json").write_text(json.dumps({"name": "diabetes-risk", "version": str(version)}))
print("Exporté vers", out)
