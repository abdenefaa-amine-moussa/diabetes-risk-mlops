"""Compare trois algorithmes et suit chaque essai dans MLflow."""
import mlflow
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from common import evaluate, load_data, make_pipeline, setup_mlflow

MODELS = {
    "logistic_regression": LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000),
    "decision_tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42),
}


def main():
    setup_mlflow()
    X_train, X_test, y_train, y_test = load_data()
    for name, model in MODELS.items():
        with mlflow.start_run(run_name=name):
            pipe = make_pipeline(model)
            metrics = evaluate(pipe, X_train, X_test, y_train, y_test)
            mlflow.log_params({"algorithm": name, **model.get_params()})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                pipe, name="model", serialization_format="cloudpickle",
                signature=infer_signature(X_train, pipe.predict(X_train)))
            print(f"{name:22s} cv_f1={metrics['cv_f1']:.3f} test_recall={metrics['test_recall']:.3f} test_f1={metrics['test_f1']:.3f}")


if __name__ == "__main__":
    main()
