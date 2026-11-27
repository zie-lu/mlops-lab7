"""Tests for input data, split behavior, model contract, and quality."""

import numpy as np

from src.data import load_data, split_data
from src.evaluate import evaluate_model
from src.train import train_model


def test_load_data():
    """Input dimensions agree, features are finite, and labels are binary."""
    X, y = load_data()
    assert X.shape[0] == y.shape[0]
    assert np.isfinite(X).all()
    assert len(np.unique(y)) == 2


def test_prediction_shape_and_labels():
    """Predictions match the number of samples and known class labels."""
    X, y = load_data()
    X_train, X_test, y_train, _ = split_data(X, y)
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    assert predictions.shape == (X_test.shape[0],)
    assert set(np.unique(predictions)).issubset(set(np.unique(y)))


def test_minimum_accuracy():
    """The seeded baseline should exceed the minimum quality threshold."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    assert evaluate_model(model, X_test, y_test) > 0.90


def test_split_sizes_and_test_size():
    """Split sizes match the requested test fraction (rounded up)."""
    X, y = load_data()
    test_size = 0.25
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)
    expected_test_count = int(np.ceil(len(y) * test_size))
    assert len(X_test) == expected_test_count
    assert len(y_test) == expected_test_count
    assert len(X_train) + len(X_test) == len(X)
    assert len(y_train) + len(y_test) == len(y)


def test_split_preserves_class_proportions():
    """Stratification keeps class ratios close in train and test partitions."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.25)
    full_ratio = np.bincount(y) / len(y)
    train_ratio = np.bincount(y_train) / len(y_train)
    test_ratio = np.bincount(y_test) / len(y_test)
    assert np.allclose(train_ratio, full_ratio, atol=0.02)
    assert np.allclose(test_ratio, full_ratio, atol=0.02)


def test_predictions_are_reproducible():
    """Same data split and random seed produce identical predictions."""
    X, y = load_data()
    X_train, X_test, y_train, _ = split_data(X, y)
    model_a = train_model(X_train, y_train)
    model_b = train_model(X_train, y_train)
    assert np.array_equal(model_a.predict(X_test), model_b.predict(X_test))
