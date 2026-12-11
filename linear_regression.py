"""A NumPy linear regressor trained with full-batch gradient descent."""
import numpy as np


class MyOwnLinearRegression:
    def __init__(self, learning_rate=0.01, n_iters=1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if (X.ndim != 2 or y.ndim != 1
                or X.shape[0] != y.shape[0] or X.shape[0] == 0):
            raise ValueError("X must be a nonempty (n, p) array and y an (n,) array.")
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            y_predicted = np.dot(X, self.weights) + self.bias
            residual = y_predicted - y
            dw = (2 / n_samples) * np.dot(X.T, residual)
            db = (2 / n_samples) * np.sum(residual)
            self.weights = self.weights - self.lr * dw
            self.bias = self.bias - self.lr * db

    def predict(self, X):
        if self.weights is None:
            raise ValueError("Call fit before predict.")
        return np.dot(np.asarray(X, dtype=float), self.weights) + self.bias
