"""Regression and classification evaluation metrics implemented from scratch."""

from __future__ import annotations

import numpy as np


def _validate_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length.")
    return yt, yp


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.mean((yt - yp) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _validate_pair(y_true, y_pred)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray | None = None
) -> np.ndarray:
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length.")
    classes = np.asarray(labels) if labels is not None else np.unique(np.concatenate([yt, yp]))
    n_classes = classes.size
    label_to_idx = {label: idx for idx, label in enumerate(classes)}
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(yt, yp):
        if t in label_to_idx and p in label_to_idx:
            cm[label_to_idx[t], label_to_idx[p]] += 1
    return cm


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length.")
    return float(np.mean(yt == yp))


def precision_score(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> float:
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    tp = int(np.sum((yt == pos_label) & (yp == pos_label)))
    fp = int(np.sum((yt != pos_label) & (yp == pos_label)))
    return float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0


def recall_score(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> float:
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    tp = int(np.sum((yt == pos_label) & (yp == pos_label)))
    fn = int(np.sum((yt == pos_label) & (yp != pos_label)))
    return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0


def f1_score(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> float:
    p = precision_score(y_true, y_pred, pos_label=pos_label)
    r = recall_score(y_true, y_pred, pos_label=pos_label)
    return float(2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0


def roc_curve(
    y_true: np.ndarray, y_scores: np.ndarray, pos_label: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt = (np.asarray(y_true).ravel() == pos_label).astype(int)
    scores = np.asarray(y_scores, dtype=np.float64).ravel()
    if yt.shape != scores.shape or yt.size == 0:
        raise ValueError("y_true and y_scores must be non-empty arrays of identical length.")

    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_curve requires both positive and negative samples.")

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = yt[order]

    distinct_idx = np.where(np.diff(sorted_scores))[0]
    threshold_idx = np.r_[distinct_idx, sorted_labels.size - 1]

    tps = np.cumsum(sorted_labels)[threshold_idx]
    fps = (1 + threshold_idx) - tps

    fpr = np.r_[0.0, fps / n_neg]
    tpr = np.r_[0.0, tps / n_pos]
    thresholds = np.r_[np.inf, sorted_scores[threshold_idx]]
    return fpr, tpr, thresholds


def roc_auc_score(y_true: np.ndarray, y_scores: np.ndarray, pos_label: int = 1) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=pos_label)
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
