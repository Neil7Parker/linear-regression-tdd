# Linear Regression with TDD

A NumPy implementation of `MyOwnLinearRegression`, trained with gradient descent.

## Run the tests

Use Python 3.12 and run:

```bash
python -m pip install -r requirements.txt
python -m pytest -v
```

## How it works

`fit(X, y)` starts with zero weights and bias, then updates them to reduce mean squared error. `predict(X)` uses the fitted parameters.

```text
y_pred = X @ weights + bias
error = y_pred - y
dw = (2 / n) * X.T @ error
db = (2 / n) * sum(error)
weights -= learning_rate * dw
bias -= learning_rate * db
```

`X` has shape `(n, p)`, weights have shape `(p,)`, and targets and predictions have shape `(n,)`. Each update uses all training samples. The learning rate must suit the scale of the input data.

## Tests and CI

`tests/test_linear_regression.py` contains six tests. The course example generates `y = 3*x + 2 + noise` and checks the fitted weight and bias within a tolerance of 0.3. The other tests check prediction shape, multiple features, a known gradient step, constant targets, unchanged inputs and prediction before fitting.

The tests were first run without the implementation, then rerun after adding the class. GitHub Actions installs NumPy and PyTest on Python 3.12 and runs the suite on pushes and pull requests to `main` or `master`.

The synthetic-data test checks parameter recovery; it is not a measure of performance on real-world data.

[Course exercise](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-5/practice-pytest-TDD-2.md)
