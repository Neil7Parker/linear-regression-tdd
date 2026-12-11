"""Instructor examples plus focused checks of the learning contract."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from linear_regression import MyOwnLinearRegression


def test_linear_regression_on_random_data():
    # Original instructor fixture and acceptance thresholds.
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10
    true_weight = 3.0
    true_bias = 2.0
    y = true_weight * X.flatten() + true_bias + np.random.randn(100) * 0.5

    model = MyOwnLinearRegression(learning_rate=0.01, n_iters=2000)
    model.fit(X, y)

    assert abs(model.weights[0] - 3.0) < 0.3
    assert abs(model.bias - 2.0) < 0.3


def test_predict_returns_correct_shape():
    model = MyOwnLinearRegression()
    X = np.array([[1], [2], [3]])
    y = np.array([2, 4, 6])
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape


def test_recovers_multiple_feature_weights():
    rng = np.random.default_rng(12)
    X = rng.uniform(-1, 1, size=(120, 2))
    y = X @ np.array([2.0, -1.5]) + 0.7
    model = MyOwnLinearRegression(learning_rate=0.05, n_iters=2000)
    model.fit(X, y)
    np.testing.assert_allclose(model.weights, [2.0, -1.5], atol=1e-6)
    assert model.bias == pytest.approx(0.7, abs=1e-6)
    np.testing.assert_allclose(model.predict([[0.2, 0.4]]), [0.5], atol=1e-6)


def test_first_gradient_step_matches_mse_derivative():
    model = MyOwnLinearRegression(learning_rate=0.1, n_iters=1)
    model.fit(np.array([[1.0], [2.0]]), np.array([3.0, 5.0]))
    assert model.weights[0] == pytest.approx(1.3)
    assert model.bias == pytest.approx(0.8)


def test_constant_target_and_inputs_are_preserved():
    X = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([3.0, 3.0, 3.0])
    original_X, original_y = X.copy(), y.copy()
    model = MyOwnLinearRegression(learning_rate=0.1, n_iters=1000)
    model.fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-10)
    np.testing.assert_array_equal(X, original_X)
    np.testing.assert_array_equal(y, original_y)


def test_predict_before_fit_is_rejected():
    with pytest.raises(ValueError, match="fit"):
        MyOwnLinearRegression().predict([[1.0]])
