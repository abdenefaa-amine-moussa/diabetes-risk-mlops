"""Données, prétraitement et évaluation partagés."""
import os
from pathlib import Path
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
EXPERIMENT = "diabetes-risk"


def setup_mlflow():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment(EXPERIMENT)


def load_data():
    df = pd.read_csv(ROOT / "data" / "diabetes.csv").drop_duplicates()
    X, y = df.drop(columns="Outcome").astype(float), df["Outcome"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def make_pipeline(model):
    zeros = ColumnTransformer(
        [("zeros", SimpleImputer(missing_values=0, strategy="median"), ZERO_COLS)],
        remainder="passthrough")
    return Pipeline([("imputer", zeros), ("scaler", StandardScaler()), ("model", model)])


def evaluate(pipe, X_train, X_test, y_train, y_test):
    cv = cross_validate(pipe, X_train, y_train, cv=5, scoring=["f1", "recall"])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {"cv_f1": cv["test_f1"].mean(), "cv_recall": cv["test_recall"].mean(),
            "test_accuracy": accuracy_score(y_test, pred),
            "test_precision": precision_score(y_test, pred),
            "test_recall": recall_score(y_test, pred),
            "test_f1": f1_score(y_test, pred),
            "test_roc_auc": roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
