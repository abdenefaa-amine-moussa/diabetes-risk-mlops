"""Classe les runs par F1 de validation croisée (le test sert seulement au rapport)."""
import mlflow
from common import EXPERIMENT, setup_mlflow

setup_mlflow()
runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["metrics.cv_f1 DESC"])
print(runs[["tags.mlflow.runName", "metrics.cv_f1", "metrics.cv_recall",
            "metrics.test_recall", "metrics.test_precision", "metrics.test_f1"]].to_string(index=False))
