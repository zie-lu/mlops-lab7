"""Evaluation helpers shared by training and tests."""

from sklearn.metrics import accuracy_score


def evaluate_model(model, X_test, y_test):
    """Return classification accuracy for the provided labeled data."""
    predictions = model.predict(X_test)
    return accuracy_score(y_test, predictions)
