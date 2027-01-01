"""Démonstration du suivi automatique (autolog)."""
import mlflow
from sklearn.linear_model import LogisticRegression
from common import load_data, make_pipeline, setup_mlflow

setup_mlflow()
mlflow.set_experiment("diabetes-autolog")
mlflow.sklearn.autolog()
X_train, X_test, y_train, y_test = load_data()
with mlflow.start_run(run_name="autolog"):
    pipe = make_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    print("score test :", pipe.score(X_test, y_test))
