import numpy as np
import pytest

from statml.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mae,
    mse,
    precision_score,
    r2_score,
    recall_score,
    rmse,
    roc_auc_score,
)
from statml.preprocessing import KFold, MinMaxScaler, StandardScaler, train_test_split


def test_standard_scaler_zero_mean_unit_variance_and_inverse():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    np.testing.assert_allclose(np.mean(Xs, axis=0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(np.std(Xs, axis=0), [1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(scaler.inverse_transform(Xs), X, atol=1e-12)


def test_standard_scaler_handles_constant_column():
    X = np.array([[5.0, 1.0], [5.0, 3.0], [5.0, 5.0]])
    Xs = StandardScaler().fit_transform(X)
    np.testing.assert_allclose(Xs[:, 0], [0.0, 0.0, 0.0])


def test_minmax_scaler_range():
    X = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    Xs = MinMaxScaler(feature_range=(-1.0, 1.0)).fit_transform(X)
    np.testing.assert_allclose(np.min(Xs, axis=0), [-1.0, -1.0])
    np.testing.assert_allclose(np.max(Xs, axis=0), [1.0, 1.0])


def test_train_test_split_reproducible_and_disjoint():
    X = np.arange(40).reshape(20, 2)
    y = np.arange(20)
    X_tr1, X_te1, y_tr1, y_te1 = train_test_split(X, y, test_size=0.25, random_state=7)
    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y, test_size=0.25, random_state=7)
    np.testing.assert_array_equal(y_tr1, y_tr2)
    np.testing.assert_array_equal(y_te1, y_te2)
    assert len(set(y_tr1) & set(y_te1)) == 0
    assert len(y_tr1) + len(y_te1) == 20


def test_kfold_non_leakage_and_complete_coverage():
    X = np.zeros((13, 2))
    kf = KFold(n_splits=4, shuffle=True, random_state=99)
    val_indices = []
    for train_idx, val_idx in kf.split(X):
        assert len(set(train_idx) & set(val_idx)) == 0
        assert len(train_idx) + len(val_idx) == 13
        val_indices.extend(val_idx.tolist())
    assert sorted(val_indices) == list(range(13))


def test_regression_metrics_exact_values():
    y_true = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred = np.array([2.5, 0.0, 2.0, 8.0])
    assert np.isclose(mse(y_true, y_pred), 0.375)
    assert np.isclose(rmse(y_true, y_pred), np.sqrt(0.375))
    assert np.isclose(mae(y_true, y_pred), 0.5)
    assert r2_score(y_true, y_true) == 1.0
    assert r2_score(y_true, y_pred) > 0.94


def test_classification_metrics_and_confusion_matrix():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 0, 1, 1])
    cm = confusion_matrix(y_true, y_pred, labels=np.array([0, 1]))
    assert cm.tolist() == [[2, 1], [1, 2]]
    assert np.isclose(accuracy_score(y_true, y_pred), 4 / 6)
    assert np.isclose(precision_score(y_true, y_pred), 2 / 3)
    assert np.isclose(recall_score(y_true, y_pred), 2 / 3)
    assert np.isclose(f1_score(y_true, y_pred), 2 / 3)


def test_roc_auc_score_perfect_and_invalid():
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert np.isclose(roc_auc_score(y_true, y_scores), 1.0)
    with pytest.raises(ValueError):
        roc_auc_score(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9]))
