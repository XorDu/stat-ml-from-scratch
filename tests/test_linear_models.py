import numpy as np
import pytest

from statml.linear_models import LinearRegression, LogisticRegression
from statml.metrics import accuracy_score, r2_score


def test_linear_regression_ols_exact_recovery():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    true_w = np.array([2.5, -1.5, 4.0])
    y = X @ true_w + 3.25
    model = LinearRegression(solver="ols").fit(X, y)
    np.testing.assert_allclose(model.weights_, true_w, atol=1e-10)
    assert np.isclose(model.bias_, 3.25, atol=1e-10)
    assert np.isclose(r2_score(y, model.predict(X)), 1.0)


def test_linear_regression_gd_convergence():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 2))
    y = 2.0 * X[:, 0] - 3.0 * X[:, 1] + 0.5
    model = LinearRegression(solver="gd", lr=0.1, n_iters=400).fit(X, y)
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert model.loss_history_[-1] < 1e-6
    np.testing.assert_allclose(model.weights_, [2.0, -3.0], atol=1e-2)


def test_linear_regression_ridge_shrinks_weights():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 4))
    y = X @ np.array([5.0, -4.0, 3.0, -2.0]) + rng.normal(0, 0.5, size=50)
    ols = LinearRegression(solver="ols", l2=0.0).fit(X, y)
    ridge = LinearRegression(solver="ols", l2=25.0).fit(X, y)
    assert np.linalg.norm(ridge.weights_) < np.linalg.norm(ols.weights_)


def test_logistic_regression_separable_classification():
    rng = np.random.default_rng(3)
    X0 = rng.normal(loc=[-2.0, -2.0], scale=0.6, size=(60, 2))
    X1 = rng.normal(loc=[2.0, 2.0], scale=0.6, size=(60, 2))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(60), np.ones(60)])

    clf = LogisticRegression(lr=0.2, n_iters=500, l2=0.01).fit(X, y)
    probs = clf.predict_proba(X)
    assert probs.shape == (120, 2)
    np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-12)
    assert clf.loss_history_[-1] < clf.loss_history_[0]
    assert accuracy_score(y, clf.predict(X)) >= 0.98


def test_logistic_regression_extreme_logits_numerical_stability():
    X = np.array([[-1000.0], [1000.0]])
    y = np.array([0, 1])
    clf = LogisticRegression(lr=0.1, n_iters=50).fit(X, y)
    probs = clf.predict_proba(X)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-12)


def test_logistic_regression_rejects_non_binary_labels():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="binary"):
        LogisticRegression().fit(X, y)


def test_unfitted_linear_and_logistic_raise():
    with pytest.raises(RuntimeError):
        LinearRegression().predict(np.array([[1.0]]))
    with pytest.raises(RuntimeError):
        LogisticRegression().predict_proba(np.array([[1.0]]))
