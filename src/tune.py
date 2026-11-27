"""Tune Random Forest parameters with Optuna and track trials in MLflow."""

import mlflow
import optuna
from optuna_integration.mlflow import MLflowCallback
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import CONFIG, tracking_uri
from src.data import load_data
from src.evaluate import evaluate_model
from src.train import MODEL_NAME, STORAGE, train_model

SEED = 42
N_TRIALS = CONFIG["tune"]["liczba_prob"]


def objective(trial, X_train, y_train):
    """Return mean five-fold accuracy without using the held-out test set."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "max_depth": trial.suggest_int("max_depth", 2, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2", None]
        ),
        "criterion": trial.suggest_categorical(
            "criterion", ["gini", "entropy", "log_loss"]
        ),
        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
    }
    fold_scores = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train_indices, validation_indices) in enumerate(
        cv.split(X_train, y_train)
    ):
        model = train_model(X_train[train_indices], y_train[train_indices], params)
        score = evaluate_model(
            model,
            X_train[validation_indices],
            y_train[validation_indices],
        )
        fold_scores.append(float(score))
        trial.report(sum(fold_scores) / len(fold_scores), step=fold)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return sum(fold_scores) / len(fold_scores)


def main():
    """Run persistent optimization and print its best result."""
    X, y = load_data()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    callback = MLflowCallback(
        tracking_uri=uri,
        metric_name="cv_accuracy",
        create_experiment=True,
    )
    study = optuna.create_study(
        study_name=MODEL_NAME,
        storage=STORAGE,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=2,
        ),
    )
    study.optimize(
        lambda trial: objective(trial, X_train, y_train),
        n_trials=N_TRIALS,
        callbacks=[callback],
    )
    print(f"Najlepsze parametry: {study.best_params}")
    print(f"Najlepsza trafnosc CV: {study.best_value:.4f}")


if __name__ == "__main__":
    main()
