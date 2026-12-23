"""Flask REST API and interactive playground for statml."""

from __future__ import annotations

from typing import Any

import numpy as np
from flask import Flask, jsonify, render_template, request

from statml.clustering import KMeans
from statml.linear_models import LinearRegression, LogisticRegression
from statml.metrics import accuracy_score, f1_score, mae, mse, r2_score, rmse
from statml.naive_bayes import GaussianNaiveBayes
from statml.tree import DecisionTreeClassifier


def _error_response(message: str, code: str = "invalid_payload", status: int = 400):
    return jsonify({"error": {"code": code, "message": message}}), status


def _parse_matrix(data: Any, name: str) -> np.ndarray:
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"'{name}' must be a non-empty 2D list of numbers.")
    try:
        arr = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must contain numeric values only.") from exc
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"'{name}' must be a non-empty 2D matrix.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' contains non-finite values.")
    return arr


def _parse_vector(data: Any, name: str, expected_len: int) -> np.ndarray:
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"'{name}' must be a non-empty 1D list.")
    try:
        arr = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must contain numeric values only.") from exc
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(f"'{name}' must be a 1D list of length {expected_len}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' contains non-finite values.")
    return arr


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "service": "stat-ml-from-scratch"})

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/v1/regression/fit-predict")
    def regression_fit_predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _error_response("Request body must be valid JSON object.")

        try:
            X_train = _parse_matrix(payload.get("X_train"), "X_train")
            y_train = _parse_vector(payload.get("y_train"), "y_train", X_train.shape[0])
            X_test_raw = payload.get("X_test")
            X_test = (
                _parse_matrix(X_test_raw, "X_test")
                if X_test_raw is not None
                else X_train
            )
            if X_test.shape[1] != X_train.shape[1]:
                raise ValueError("X_test feature count must match X_train.")

            solver = payload.get("solver", "ols")
            lr = float(payload.get("lr", 0.05))
            n_iters = int(payload.get("n_iters", 500))
            l2 = float(payload.get("l2", 0.0))

            model = LinearRegression(solver=solver, lr=lr, n_iters=n_iters, l2=l2)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
        except (ValueError, TypeError) as exc:
            return _error_response(str(exc))

        train_preds = model.predict(X_train)
        return jsonify(
            {
                "model": "LinearRegression",
                "solver": solver,
                "weights": model.weights_.tolist() if model.weights_ is not None else [],
                "bias": model.bias_,
                "predictions": preds.tolist(),
                "loss_history": model.loss_history_,
                "train_metrics": {
                    "mse": mse(y_train, train_preds),
                    "rmse": rmse(y_train, train_preds),
                    "mae": mae(y_train, train_preds),
                    "r2": r2_score(y_train, train_preds),
                },
            }
        )

    @app.post("/api/v1/classification/fit-predict")
    def classification_fit_predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _error_response("Request body must be valid JSON object.")

        try:
            X_train = _parse_matrix(payload.get("X_train"), "X_train")
            y_train = _parse_vector(payload.get("y_train"), "y_train", X_train.shape[0])
            X_test_raw = payload.get("X_test")
            X_test = (
                _parse_matrix(X_test_raw, "X_test")
                if X_test_raw is not None
                else X_train
            )
            if X_test.shape[1] != X_train.shape[1]:
                raise ValueError("X_test feature count must match X_train.")

            model_name = payload.get("model", "logistic")
            params = payload.get("params") or {}
            if not isinstance(params, dict):
                raise ValueError("'params' must be a JSON object.")

            loss_history: list[float] = []
            if model_name == "logistic":
                clf = LogisticRegression(
                    lr=float(params.get("lr", 0.2)),
                    n_iters=int(params.get("n_iters", 400)),
                    l2=float(params.get("l2", 0.01)),
                )
                clf.fit(X_train, y_train)
                loss_history = clf.loss_history_
            elif model_name == "gaussian_nb":
                clf = GaussianNaiveBayes(
                    var_smoothing=float(params.get("var_smoothing", 1e-9))
                )
                clf.fit(X_train, y_train)
            elif model_name == "decision_tree":
                max_depth_raw = params.get("max_depth")
                clf = DecisionTreeClassifier(
                    criterion=str(params.get("criterion", "gini")),
                    max_depth=int(max_depth_raw) if max_depth_raw is not None else None,
                    min_samples_split=int(params.get("min_samples_split", 2)),
                )
                clf.fit(X_train, y_train)
            else:
                raise ValueError(
                    "model must be 'logistic', 'gaussian_nb', or 'decision_tree'."
                )

            preds = clf.predict(X_test)
            probs = clf.predict_proba(X_test)
            train_preds = clf.predict(X_train)
        except (ValueError, TypeError) as exc:
            return _error_response(str(exc))

        metrics: dict[str, float] = {
            "accuracy": accuracy_score(y_train, train_preds),
        }
        if np.unique(y_train).size <= 2 and set(np.unique(y_train).tolist()).issubset({0.0, 1.0}):
            metrics["f1"] = f1_score(y_train, train_preds)

        return jsonify(
            {
                "model": model_name,
                "predictions": preds.tolist(),
                "probabilities": probs.tolist(),
                "loss_history": loss_history,
                "train_metrics": metrics,
            }
        )

    @app.post("/api/v1/clustering/kmeans")
    def clustering_kmeans():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _error_response("Request body must be valid JSON object.")

        try:
            X = _parse_matrix(payload.get("X"), "X")
            n_clusters = int(payload.get("n_clusters", 3))
            max_iter = int(payload.get("max_iter", 300))
            random_state_raw = payload.get("random_state", 42)
            random_state = int(random_state_raw) if random_state_raw is not None else None

            km = KMeans(
                n_clusters=n_clusters,
                max_iter=max_iter,
                random_state=random_state,
            ).fit(X)
        except (ValueError, TypeError) as exc:
            return _error_response(str(exc))

        return jsonify(
            {
                "model": "KMeans",
                "n_clusters": n_clusters,
                "centroids": km.cluster_centers_.tolist() if km.cluster_centers_ is not None else [],
                "labels": km.labels_.tolist() if km.labels_ is not None else [],
                "inertia": km.inertia_,
                "n_iter": km.n_iter_,
            }
        )

    return app


app = create_app()
