import numpy as np
import pytest

from statml.benchmarks import run_benchmarks
from statml.clustering import KMeans
from statml.metrics import accuracy_score
from statml.naive_bayes import GaussianNaiveBayes
from statml.tree import DecisionTreeClassifier


def test_gaussian_naive_bayes_multiclass_and_probabilities():
    rng = np.random.default_rng(10)
    X0 = rng.normal(loc=[-3.0, 0.0], scale=0.5, size=(40, 2))
    X1 = rng.normal(loc=[0.0, 3.0], scale=0.5, size=(40, 2))
    X2 = rng.normal(loc=[3.0, -2.0], scale=0.5, size=(40, 2))
    X = np.vstack([X0, X1, X2])
    y = np.concatenate([np.zeros(40), np.ones(40), np.full(40, 2)])

    gnb = GaussianNaiveBayes().fit(X, y)
    probs = gnb.predict_proba(X)
    assert probs.shape == (120, 3)
    np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-12)
    assert accuracy_score(y, gnb.predict(X)) >= 0.98


def test_gaussian_naive_bayes_zero_variance_smoothing():
    X = np.array([[1.0, 0.0], [1.0, 0.0], [2.0, 1.0], [2.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    gnb = GaussianNaiveBayes(var_smoothing=1e-6).fit(X, y)
    probs = gnb.predict_proba(X)
    assert np.all(np.isfinite(probs))
    np.testing.assert_array_equal(gnb.predict(X), y)


def test_kmeans_centroid_recovery_and_inertia():
    rng = np.random.default_rng(11)
    true_centers = np.array([[-5.0, -5.0], [0.0, 5.0], [5.0, -5.0]])
    X = np.vstack([rng.normal(loc=c, scale=0.3, size=(50, 2)) for c in true_centers])

    km = KMeans(n_clusters=3, random_state=11).fit(X)
    assert km.cluster_centers_.shape == (3, 2)
    assert km.inertia_ > 0.0

    # Each recovered centroid should be close to one of the true centers.
    for center in km.cluster_centers_:
        min_dist = min(np.linalg.norm(center - tc) for tc in true_centers)
        assert min_dist < 0.2


def test_kmeans_predict_assigns_nearest_centroid():
    X = np.array([[0.0, 0.0], [0.1, 0.1], [10.0, 10.0], [10.1, 9.9]])
    km = KMeans(n_clusters=2, random_state=42).fit(X)
    preds = km.predict(np.array([[0.05, 0.05], [10.05, 9.95]]))
    assert preds[0] != preds[1]


def test_kmeans_rejects_too_many_clusters():
    with pytest.raises(ValueError):
        KMeans(n_clusters=5).fit(np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_decision_tree_solves_xor_with_gini_and_entropy():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])

    for criterion in ("gini", "entropy"):
        clf = DecisionTreeClassifier(criterion=criterion, max_depth=3).fit(X, y)
        preds = clf.predict(X)
        probs = clf.predict_proba(X)
        np.testing.assert_array_equal(preds, y)
        np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-12)


def test_decision_tree_max_depth_limits_pure_splits():
    X = np.arange(16, dtype=float).reshape(8, 2)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    shallow = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert shallow.predict(X).shape == (8,)


def test_decision_tree_invalid_params_raise():
    with pytest.raises(ValueError):
        DecisionTreeClassifier(criterion="invalid")
    with pytest.raises(ValueError):
        DecisionTreeClassifier(min_samples_split=1)


def test_benchmarks_run_end_to_end():
    rows = run_benchmarks()
    assert len(rows) == 5
    by_model = {r.model: r for r in rows}
    assert by_model["LinearRegression (OLS)"].metric_value > 0.95
    assert by_model["LogisticRegression (GD)"].metric_value > 0.95
    assert by_model["GaussianNaiveBayes"].metric_value > 0.95
    assert by_model["DecisionTree (CART)"].metric_value > 0.90
    assert by_model["KMeans (k-means++)"].metric_value > 0.0
