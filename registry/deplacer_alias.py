"""Usage : python registry/deplacer_alias.py <version>"""
import sys
from pathlib import Path
from mlflow import MlflowClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from common import setup_mlflow

setup_mlflow()
MlflowClient().set_registered_model_alias("diabetes-risk", "champion", sys.argv[1])
print("champion ->", sys.argv[1])
