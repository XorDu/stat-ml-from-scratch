"""Linear and logistic regression models implemented from scratch with NumPy."""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function."""
    z_clipped = np.clip(z, -500.0, 500.0)
    return np.where(
        z_clipped >= 0.0,
        1.0 / (1.0 + np.exp(-z_clipped)),
        np.exp(z_clipped) / (1.0 + np.exp(z_clipped)),
    )


class LinearRegression:
    """Linear Regression supporting closed-form OLS/Ridge and Batch Gradient Descent."""

    def __init__(
        self,
        solver: str = "ols",
        lr: float = 0.05,
        n_iters: int = 1000,
        l2: float = 0.0,
    ) -> None:
        if solver not in ("ols", "gd"):
            raise ValueError("solver must be 'ols' or 'gd'.")
        if lr <= 0.0:
            raise ValueError("lr must be positive.")
        if n_iters < 1:
            raise ValueError("n_iters must be at least 1.")
        if l2 < 0.0:
            raise ValueError("l2 regularization must be non-negative.")

        self.solver = solver
        self.lr = lr
        self.n_iters = n_iters
        self.l2 = l2
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegression:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples.")

        n_samples, n_features = X_arr.shape
        self.loss_history_ = []

        if self.solver == "ols":
            # Augment with bias column; do not penalize the intercept term.
            X_aug = np.column_stack([np.ones(n_samples), X_arr])
            reg = np.eye(n_features + 1, dtype=np.float64) * self.l2
            reg[0, 0] = 0.0
            lhs = X_aug.T @ X_aug + reg
            rhs = X_aug.T @ y_arr
            theta = np.linalg.pinv(lhs) @ rhs
            self.bias_ = float(theta[0])
            self.weights_ = theta[1:]
            preds = X_arr @ self.weights_ + self.bias_
            self.loss_history_.append(float(np.mean((preds - y_arr) ** 2)))
            return self

        self.weights_ = np.zeros(n_features, dtype=np.float64)
        self.bias_ = 0.0
        for _ in range(self.n_iters):
            preds = X_arr @ self.weights_ + self.bias_
            errors = preds - y_arr
            loss = float(np.mean(errors**2) + (self.l2 / (2.0 * n_samples)) * np.sum(self.weights_**2))
            self.loss_history_.append(loss)

            grad_w = (2.0 / n_samples) * (X_arr.T @ errors) + (self.l2 / n_samples) * self.weights_
            grad_b = (2.0 / n_samples) * float(np.sum(errors))
            self.weights_ -= self.lr * grad_w
            self.bias_ -= self.lr * grad_b

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("LinearRegression must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr @ self.weights_ + self.bias_


class LogisticRegression:
    """Binary Logistic Regression trained with Batch Gradient Descent and L2 penalty."""

    def __init__(
        self,
        lr: float = 0.1,
        n_iters: int = 1000,
        l2: float = 0.0,
        threshold: float = 0.5,
    ) -> None:
        if lr <= 0.0:
            raise ValueError("lr must be positive.")
        if n_iters < 1:
            raise ValueError("n_iters must be at least 1.")
        if l2 < 0.0:
            raise ValueError("l2 regularization must be non-negative.")

        self.lr = lr
        self.n_iters = n_iters
        self.l2 = l2
        self.threshold = threshold
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegression:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples.")
        unique_labels = np.unique(y_arr)
        if not np.all(np.isin(unique_labels, [0.0, 1.0])):
            raise ValueError("LogisticRegression supports binary labels {0, 1}.")

        n_samples, n_features = X_arr.shape
        self.weights_ = np.zeros(n_features, dtype=np.float64)
        self.bias_ = 0.0
        self.loss_history_ = []
        eps = 1e-12

        for _ in range(self.n_iters):
            logits = X_arr @ self.weights_ + self.bias_
            probs = _sigmoid(logits)
            probs_safe = np.clip(probs, eps, 1.0 - eps)
            ce_loss = -np.mean(y_arr * np.log(probs_safe) + (1.0 - y_arr) * np.log(1.0 - probs_safe))
            reg_loss = (self.l2 / (2.0 * n_samples)) * float(np.sum(self.weights_**2))
            self.loss_history_.append(float(ce_loss + reg_loss))

            errors = probs - y_arr
            grad_w = (X_arr.T @ errors) / n_samples + (self.l2 / n_samples) * self.weights_
            grad_b = float(np.mean(errors))
            self.weights_ -= self.lr * grad_w
            self.bias_ -= self.lr * grad_b

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("LogisticRegression must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        p1 = _sigmoid(X_arr @ self.weights_ + self.bias_)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)
