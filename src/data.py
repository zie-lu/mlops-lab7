"""Loading and splitting the example Breast Cancer Wisconsin dataset."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_data():
    """Return the feature matrix and binary labels from scikit-learn."""
    dataset = load_breast_cancer()
    return dataset.data, dataset.target


def split_data(X, y, test_size=0.2, random_state=42):
    """Split features and labels while preserving class proportions."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
