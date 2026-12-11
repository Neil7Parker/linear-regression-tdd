# Linear Regression from Scratch with TDD

This project implements the instructor's `MyOwnLinearRegression` using NumPy and full-batch gradient descent. It does not call a machine-learning estimator library.

## Run

Use Python 3.12 from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -v
```

## Structure and responsibilities

- `linear_regression.py`: the class stores learned weights and bias, trains in `fit`, and calculates predictions in `predict`.
- `tests/test_linear_regression.py`: the instructor's two original tests plus focused numerical and behavioral checks.
- `requirements.txt`: NumPy for arrays and PyTest for automated assertions.
- `.github/workflows/test.yml`: checks out the source, sets up Python, installs dependencies and runs tests on pushes and pull requests to `main` or `master`.

## How learning works

For `n` examples and `p` features, `X` has shape `(n, p)`, `weights` has shape `(p,)`, and `y` and predictions have shape `(n,)`.

The model predicts `y_hat = X @ weights + bias` and minimizes mean squared error: `MSE = mean((y_hat - y) ** 2)`. For residual vector `r = y_hat - y`, its gradients are:

```text
dw = (2 / n) * X.T @ r
db = (2 / n) * sum(r)
weights = weights - learning_rate * dw
bias = bias - learning_rate * db
```

Each iteration uses all training examples. Subtracting the gradients moves parameters toward lower loss when the learning rate is suitable. A large rate or badly scaled features can make training diverge; the code does not automatically scale features or choose a rate.

## TDD and test coverage

The tests were written and run before the implementation existed. Collection failed with `ModuleNotFoundError: No module named 'linear_regression'` (Red). The model was then implemented and the same tests were run again (Green). The local Red and Green logs are kept with the course verification records outside this public source tree.

The suite checks:

1. The original seeded noisy fixture approximately recovers weight `3` and bias `2`, using the instructor's tolerance `0.3`.
2. The original prediction-shape requirement.
3. Recovery of two independent feature coefficients and a prediction on a new point.
4. An analytically calculated first gradient step, including its sign and factor of two.
5. Constant targets and preservation of input arrays.
6. Rejection of prediction before training.

Passing these tests demonstrates the tested behaviors, not correctness for every dataset. The seeded coefficient check is a training-recovery test, not a held-out generalization benchmark.

## CI interpretation

Commit and push this project to its own GitHub repository. A green completed Actions run means the installed environment executed all tests successfully. If any assertion fails, PyTest returns a nonzero exit code and the job fails. This pipeline performs continuous integration (automated testing); it does not deploy a service.

## Course source

[Instructor exercise 2](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-5/practice-pytest-TDD-2.md)
