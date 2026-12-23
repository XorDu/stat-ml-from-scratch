"""CART Decision Tree Classifier implemented from scratch with NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class _TreeNode:
    feature_idx: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: np.ndarray | None = None  # Class counts at leaf


class DecisionTreeClassifier:
    """CART Decision Tree Classifier supporting Gini impurity and Entropy."""

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
    ) -> None:
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'.")
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth must be at least 1.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")

        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.classes_: np.ndarray | None = None
        self.n_classes_: int = 0
        self.tree_: _TreeNode | None = None

    def _impurity(self, counts: np.ndarray) -> float:
        total = float(np.sum(counts))
        if total == 0.0:
            return 0.0
        probs = counts / total
        if self.criterion == "gini":
            return float(1.0 - np.sum(probs**2))
        nonzero = probs[probs > 0.0]
        return float(-np.sum(nonzero * np.log2(nonzero)))

    def _best_split(
        self, X: np.ndarray, y_idx: np.ndarray
    ) -> tuple[int | None, float | None]:
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None, None

        parent_counts = np.bincount(y_idx, minlength=self.n_classes_)
        parent_impurity = self._impurity(parent_counts)
        if parent_impurity == 0.0:
            return None, None

        best_gain = -1.0
        best_feature: int | None = None
        best_threshold: float | None = None

        for feat in range(n_features):
            order = np.argsort(X[:, feat], kind="mergesort")
            x_sorted = X[order, feat]
            y_sorted = y_idx[order]

            left_counts = np.zeros(self.n_classes_, dtype=int)
            right_counts = parent_counts.copy()

            for i in range(1, n_samples):
                cls = y_sorted[i - 1]
                left_counts[cls] += 1
                right_counts[cls] -= 1

                if x_sorted[i] == x_sorted[i - 1]:
                    continue

                left_imp = self._impurity(left_counts)
                right_imp = self._impurity(right_counts)
                weighted = (i / n_samples) * left_imp + ((n_samples - i) / n_samples) * right_imp
                gain = parent_impurity - weighted
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feat
                    best_threshold = float(0.5 * (x_sorted[i - 1] + x_sorted[i]))

        return best_feature, best_threshold

    def _build_tree(self, X: np.ndarray, y_idx: np.ndarray, depth: int) -> _TreeNode:
        counts = np.bincount(y_idx, minlength=self.n_classes_)
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or X.shape[0] < self.min_samples_split
            or np.sum(counts > 0) <= 1
        ):
            return _TreeNode(value=counts.astype(np.float64))

        feat, threshold = self._best_split(X, y_idx)
        if feat is None or threshold is None:
            return _TreeNode(value=counts.astype(np.float64))

        left_mask = X[:, feat] <= threshold
        right_mask = ~left_mask
        if not np.any(left_mask) or not np.any(right_mask):
            return _TreeNode(value=counts.astype(np.float64))

        left_node = self._build_tree(X[left_mask], y_idx[left_mask], depth + 1)
        right_node = self._build_tree(X[right_mask], y_idx[right_mask], depth + 1)
        return _TreeNode(
            feature_idx=feat,
            threshold=threshold,
            left=left_node,
            right=right_node,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifier:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y).ravel()
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples.")

        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        self.n_classes_ = self.classes_.size
        self.tree_ = self._build_tree(X_arr, y_idx, depth=0)
        return self

    def _predict_counts(self, x: np.ndarray, node: _TreeNode) -> np.ndarray:
        if node.value is not None:
            return node.value
        assert node.feature_idx is not None and node.threshold is not None
        if x[node.feature_idx] <= node.threshold:
            assert node.left is not None
            return self._predict_counts(x, node.left)
        assert node.right is not None
        return self._predict_counts(x, node.right)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeClassifier must be fitted before prediction.")
        X_arr = np.asarray(X, dtype=np.float64)
        counts = np.vstack([self._predict_counts(row, self.tree_) for row in X_arr])
        return counts / np.sum(counts, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("DecisionTreeClassifier must be fitted before prediction.")
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
