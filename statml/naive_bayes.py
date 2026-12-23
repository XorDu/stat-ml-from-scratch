"""Gaussian Naive Bayes classifier implemented from scratch with NumPy."""

from __future__ import annotations

import numpy as np


class GaussianNaiveBayes:
    """Gaussian Naive Bayes using log-likelihoods and variance smoothing."""

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        if var_smoothing < 0.0:
            raise ValueError("var_smoothing must be non-negative.")
        self.var_smoothing = var_smoothing
        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.theta_: np.ndarray | None = None
        self.var_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianNaiveBayes:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y).ravel()
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples.")

        self.classes_ = np.unique(y_arr)
        n_classes = self.classes_.size
        n_features = X_arr.shape[1]

        self.theta_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.var_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.class_log_prior_ = np.zeros(n_classes, dtype=np.float64)

        epsilon = self.var_smoothing * float(np.var(X_arr, axis=0).max())
        if epsilon == 0.0:
            epsilon = max(self.var_smoothing, 1e-12)

        for idx, cls in enumerate(self.classes_):
            X_c = X_arr[y_arr == cls]
            self.class_log_prior_[idx] = np.log(X_c.shape[0] / X_arr.shape[0])
            self.theta_[idx, :] = np.mean(X_c, axis=0)
            self.var_[idx, :] = np.var(X_c, axis=0) + epsilon

        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        if (
            self.classes_ is None
            or self.theta_ is None
            or self.var_ is None
            or self.class_log_prior_ is None
        ):
            raise RuntimeError("GaussianNaiveBayes must be fitted before prediction.")

        X_arr = np.asarray(X, dtype=np.float64)
        jll = np.zeros((X_arr.shape[0], self.classes_.size), dtype=np.float64)
        for idx in range(self.classes_.size):
            mean = self.theta_[idx]
            var = self.var_[idx]
            log_det = -0.5 * np.sum(np.log(2.0 * np.pi * var))
            quad = -0.5 * np.sum(((X_arr - mean) ** 2) / var, axis=1)
            jll[:, idx] = self.class_log_prior_[idx] + log_det + quad
        return jll

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        jll = self._joint_log_likelihood(X)
        # Log-sum-exp trick for numerical stability.
        max_log = np.max(jll, axis=1, keepdims=True)
        exp_shifted = np.exp(jll - max_log)
        return exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("GaussianNaiveBayes must be fitted before prediction.")
        jll = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(jll, axis=1)]
