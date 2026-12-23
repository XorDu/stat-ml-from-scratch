"""Reproducible synthetic benchmarks for statml algorithms."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from statml.clustering import KMeans
from statml.linear_models import LinearRegression, LogisticRegression
from statml.metrics import accuracy_score, r2_score, rmse, roc_auc_score
from statml.naive_bayes import GaussianNaiveBayes
from statml.preprocessing import StandardScaler, train_test_split
from statml.tree import DecisionTreeClassifier


@dataclass
class BenchmarkRow:
    model: str
    task: str
    metric_name: str
    metric_value: float
    aux_name: str
    aux_value: float
    elapsed_ms: float


def make_regression_data(
    n_samples: int = 300, n_features: int = 4, noise: float = 0.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    true_w = np.array([3.5, -2.0, 1.2, 4.1][:n_features], dtype=np.float64)
    y = X @ true_w + 1.5 + rng.normal(0.0, noise, size=n_samples)
    return X, y


def make_binary_classification_data(
    n_samples: int = 400, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    half = n_samples // 2
    c0 = rng.normal(loc=[-1.5, -1.2], scale=1.0, size=(half, 2))
    c1 = rng.normal(loc=[1.5, 1.4], scale=1.0, size=(n_samples - half, 2))
    X = np.vstack([c0, c1])
    y = np.concatenate([np.zeros(half, dtype=int), np.ones(n_samples - half, dtype=int)])
    return X, y


def make_clustering_data(
    n_samples: int = 300, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    per = n_samples // 3
    c0 = rng.normal(loc=[-4.0, -3.0], scale=0.6, size=(per, 2))
    c1 = rng.normal(loc=[0.0, 4.0], scale=0.6, size=(per, 2))
    c2 = rng.normal(loc=[4.0, -2.0], scale=0.6, size=(n_samples - 2 * per, 2))
    X = np.vstack([c0, c1, c2])
    y = np.concatenate([np.zeros(per), np.ones(per), np.full(n_samples - 2 * per, 2)])
    return X, y


def run_benchmarks() -> list[BenchmarkRow]:
    results: list[BenchmarkRow] = []

    # 1. Linear Regression (OLS)
    Xr, yr = make_regression_data()
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.25, random_state=42)
    t0 = time.perf_counter()
    ols = LinearRegression(solver="ols").fit(Xr_tr, yr_tr)
    pred_ols = ols.predict(Xr_te)
    results.append(
        BenchmarkRow(
            model="LinearRegression (OLS)",
            task="Regression",
            metric_name="R2",
            metric_value=r2_score(yr_te, pred_ols),
            aux_name="RMSE",
            aux_value=rmse(yr_te, pred_ols),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    )

    # 2. Classification models
    Xc, yc = make_binary_classification_data()
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, random_state=42)
    scaler = StandardScaler()
    Xc_tr_s = scaler.fit_transform(Xc_tr)
    Xc_te_s = scaler.transform(Xc_te)

    t0 = time.perf_counter()
    logreg = LogisticRegression(lr=0.2, n_iters=600, l2=0.01).fit(Xc_tr_s, yc_tr)
    probs_lr = logreg.predict_proba(Xc_te_s)[:, 1]
    preds_lr = logreg.predict(Xc_te_s)
    results.append(
        BenchmarkRow(
            model="LogisticRegression (GD)",
            task="Classification",
            metric_name="Accuracy",
            metric_value=accuracy_score(yc_te, preds_lr),
            aux_name="ROC-AUC",
            aux_value=roc_auc_score(yc_te, probs_lr),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    )

    t0 = time.perf_counter()
    gnb = GaussianNaiveBayes().fit(Xc_tr_s, yc_tr)
    probs_nb = gnb.predict_proba(Xc_te_s)[:, 1]
    preds_nb = gnb.predict(Xc_te_s)
    results.append(
        BenchmarkRow(
            model="GaussianNaiveBayes",
            task="Classification",
            metric_name="Accuracy",
            metric_value=accuracy_score(yc_te, preds_nb),
            aux_name="ROC-AUC",
            aux_value=roc_auc_score(yc_te, probs_nb),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    )

    t0 = time.perf_counter()
    tree = DecisionTreeClassifier(criterion="gini", max_depth=4).fit(Xc_tr, yc_tr)
    probs_dt = tree.predict_proba(Xc_te)[:, 1]
    preds_dt = tree.predict(Xc_te)
    results.append(
        BenchmarkRow(
            model="DecisionTree (CART)",
            task="Classification",
            metric_name="Accuracy",
            metric_value=accuracy_score(yc_te, preds_dt),
            aux_name="ROC-AUC",
            aux_value=roc_auc_score(yc_te, probs_dt),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    )

    # 3. KMeans Clustering
    Xk, _ = make_clustering_data()
    t0 = time.perf_counter()
    km = KMeans(n_clusters=3, random_state=42).fit(Xk)
    results.append(
        BenchmarkRow(
            model="KMeans (k-means++)",
            task="Clustering",
            metric_name="Inertia",
            metric_value=km.inertia_,
            aux_name="Iterations",
            aux_value=float(km.n_iter_),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    )

    return results


def main() -> None:
    rows = run_benchmarks()
    header = (
        f"{'Model':<26} | {'Task':<14} | {'Primary':<18} | {'Secondary':<18} | {'Time (ms)':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        p_str = f"{r.metric_name}={r.metric_value:.4f}"
        s_str = f"{r.aux_name}={r.aux_value:.4f}"
        print(
            f"{r.model:<26} | {r.task:<14} | {p_str:<18} | {s_str:<18} | {r.elapsed_ms:>9.2f}"
        )


if __name__ == "__main__":
    main()
