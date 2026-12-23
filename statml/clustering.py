"""K-Means clustering with k-means++ initialization implemented from scratch."""

from __future__ import annotations

import numpy as np


class KMeans:
    """K-Means clustering using k-means++ initialization and Euclidean distance."""

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1.")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1.")
        if tol < 0.0:
            raise ValueError("tol must be non-negative.")

        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = 0.0
        self.n_iter_: int = 0

    def _init_centroids_plus_plus(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        n_samples = X.shape[0]
        centroids = np.empty((self.n_clusters, X.shape[1]), dtype=np.float64)
        first_idx = int(rng.integers(0, n_samples))
        centroids[0] = X[first_idx]

        closest_dist_sq = np.sum((X - centroids[0]) ** 2, axis=1)
        for c_idx in range(1, self.n_clusters):
            total = float(np.sum(closest_dist_sq))
            if total == 0.0:
                next_idx = int(rng.integers(0, n_samples))
            else:
                probs = closest_dist_sq / total
                next_idx = int(rng.choice(n_samples, p=probs))
            centroids[c_idx] = X[next_idx]
            dist_sq = np.sum((X - centroids[c_idx]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, dist_sq)

        return centroids

    def fit(self, X: np.ndarray) -> KMeans:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if X_arr.shape[0] < self.n_clusters:
            raise ValueError("n_clusters cannot exceed the number of samples.")

        rng = np.random.default_rng(self.random_state)
        centroids = self._init_centroids_plus_plus(X_arr, rng)
        labels = np.zeros(X_arr.shape[0], dtype=int)

        for it in range(1, self.max_iter + 1):
            dists_sq = np.sum((X_arr[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dists_sq, axis=1)

            new_centroids = np.empty_like(centroids)
            for k in range(self.n_clusters):
                members = X_arr[labels == k]
                if members.shape[0] == 0:
                    # Re-seed empty cluster to farthest point from current centroids.
                    min_dists = np.min(dists_sq, axis=1)
                    new_centroids[k] = X_arr[int(np.argmax(min_dists))]
                else:
                    new_centroids[k] = np.mean(members, axis=0)

            shift = float(np.sqrt(np.sum((new_centroids - centroids) ** 2)))
            centroids = new_centroids
            self.n_iter_ = it
            if shift <= self.tol:
                break

        final_dists_sq = np.sum((X_arr[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(final_dists_sq, axis=1)
        self.cluster_centers_ = centroids
        self.labels_ = labels
        self.inertia_ = float(np.sum(final_dists_sq[np.arange(X_arr.shape[0]), labels]))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("KMeans must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        dists_sq = np.sum(
            (X_arr[:, None, :] - self.cluster_centers_[None, :, :]) ** 2, axis=2
        )
        return np.argmin(dists_sq, axis=1)
