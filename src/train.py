"""Train the final model and log it to MLflow Model Registry."""

import os

import optuna
from sklearn.ensemble import RandomForestClassifier

from src.config import CONFIG, tracking_uri
from src.data import load_data, split_data
from src.evaluate import evaluate_model

STORAGE = os.getenv("OPTUNA_STORAGE", CONFIG["tune"]["storage"])
MODEL_NAME = CONFIG["model"]["nazwa"]
MODEL_ALIAS = CONFIG["model"]["alias"]
EXPERIMENT_NAME = CONFIG["train"]["eksperyment"]
DEFAULT_PARAMS = CONFIG["train"]["domyslne_parametry"]


def get_best_params():
    """Load tuned parameters or return the documented baseline defaults."""
    try:
        study = optuna.load_study(study_name=MODEL_NAME, storage=STORAGE)
        return study.best_params
    except (KeyError, ValueError):
        print("Studium Optuny nie istnieje; uzyto parametrow domyslnych.")
        return DEFAULT_PARAMS.copy()


def train_model(X_train, y_train, params=None):
    """Fit and return a seeded Random Forest classifier."""
    model_params = DEFAULT_PARAMS.copy() if params is None else params.copy()
    model = RandomForestClassifier(random_state=42, n_jobs=-1, **model_params)
    model.fit(X_train, y_train)
    return model


def main():
    """Train once with selected parameters, evaluate, and register the model."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    params = get_best_params()
    model = train_model(X_train, y_train, params)
    accuracy = float(evaluate_model(model, X_test, y_test))
    print(f"Trafnosc modelu na zbiorze testowym: {accuracy:.4f}")

    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    signature = infer_signature(X_train, model.predict(X_train))
    with mlflow.start_run(run_name=EXPERIMENT_NAME):
        mlflow.log_params(params)
        mlflow.log_metric("accuracy", accuracy)
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=X_train[:5],
            registered_model_name=MODEL_NAME,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        client = mlflow.tracking.MlflowClient()
        client.set_registered_model_alias(
            MODEL_NAME, MODEL_ALIAS, model_info.registered_model_version
        )


if __name__ == "__main__":
    main()
