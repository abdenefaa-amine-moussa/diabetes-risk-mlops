"""Enregistre le meilleur run dans le registry avec l'alias champion."""
import sys
from pathlib import Path
import mlflow
from mlflow import MlflowClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from common import EXPERIMENT, setup_mlflow

setup_mlflow()
best = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["metrics.cv_f1 DESC"], max_results=1).iloc[0]
version = mlflow.register_model(f"runs:/{best.run_id}/model", "diabetes-risk").version
MlflowClient().set_registered_model_alias("diabetes-risk", "champion", version)
print(f"{best['tags.mlflow.runName']} -> diabetes-risk v{version} (@champion)")
