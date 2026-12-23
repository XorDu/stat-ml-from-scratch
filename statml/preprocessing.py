"""Data preprocessing and resampling utilities using NumPy."""

from __future__ import annotations

from typing import Iterator

import numpy as np


class StandardScaler:
    """Standardize features by removing the mean and scaling to unit variance."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> StandardScaler:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        self.mean_ = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        # Avoid division by zero for constant features.
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before calling transform.")
        arr = np.asarray(X, dtype=np.float64)
        return (arr - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before calling inverse_transform.")
        arr = np.asarray(X, dtype=np.float64)
        return arr * self.scale_ + self.mean_


class MinMaxScaler:
    """Scale features to a given [min, max] range (default [0, 1])."""

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        if feature_range[0] >= feature_range[1]:
            raise ValueError("feature_range[0] must be strictly less than feature_range[1].")
        self.feature_range = feature_range
        self.data_min_: np.ndarray | None = None
        self.data_max_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> MinMaxScaler:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        self.data_min_ = np.min(arr, axis=0)
        self.data_max_ = np.max(arr, axis=0)
        data_range = self.data_max_ - self.data_min_
        safe_range = np.where(data_range == 0.0, 1.0, data_range)
        low, high = self.feature_range
        self.scale_ = (high - low) / safe_range
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.data_min_ is None or self.scale_ is None:
            raise RuntimeError("MinMaxScaler must be fitted before calling transform.")
        arr = np.asarray(X, dtype=np.float64)
        low = self.feature_range[0]
        return (arr - self.data_min_) * self.scale_ + low

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    shuffle: bool = True,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays into random train and test subsets."""
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and y must have the same number of samples.")
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be between 0 and 1.")

    n_samples = X_arr.shape[0]
    n_test = max(1, int(round(n_samples * test_size)))
    if n_test >= n_samples:
        raise ValueError("test_size leaves no samples for training.")

    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return X_arr[train_idx], X_arr[test_idx], y_arr[train_idx], y_arr[test_idx]


class KFold:
    """K-Folds cross-validator providing train/validation index splits."""

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = False,
        random_state: int | None = None,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n_samples = np.asarray(X).shape[0]
        if self.n_splits > n_samples:
            raise ValueError("n_splits cannot exceed the number of samples.")

        indices = np.arange(n_samples)
        if self.shuffle:
            rng = np.random.default_rng(self.random_state)
            rng.shuffle(indices)

        fold_sizes = np.full(self.n_splits, n_samples // self.n_splits, dtype=int)
        fold_sizes[: n_samples % self.n_splits] += 1

        current = 0
        for fold_size in fold_sizes:
            val_idx = indices[current : current + fold_size]
            train_idx = np.concatenate((indices[:current], indices[current + fold_size :]))
            yield train_idx, val_idx
            current += fold_size
