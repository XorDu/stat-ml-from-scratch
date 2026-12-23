import pytest

from api.app import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"


def test_index_serves_playground(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"stat-ml-from-scratch" in resp.data


def test_regression_ols_and_gd(client):
    X = [[1.0], [2.0], [3.0], [4.0]]
    y = [3.0, 5.0, 7.0, 9.0]

    ols = client.post(
        "/api/v1/regression/fit-predict",
        json={"X_train": X, "y_train": y, "X_test": [[5.0]], "solver": "ols"},
    )
    assert ols.status_code == 200
    body = ols.get_json()
    assert abs(body["predictions"][0] - 11.0) < 1e-6
    assert body["train_metrics"]["r2"] > 0.999

    gd = client.post(
        "/api/v1/regression/fit-predict",
        json={"X_train": X, "y_train": y, "solver": "gd", "lr": 0.05, "n_iters": 400},
    )
    assert gd.status_code == 200
    assert len(gd.get_json()["loss_history"]) == 400


def test_classification_logistic(client):
    resp = client.post(
        "/api/v1/classification/fit-predict",
        json={
            "X_train": [[-2.0, -2.0], [-1.5, -1.0], [2.0, 2.0], [1.5, 1.0]],
            "y_train": [0, 0, 1, 1],
            "model": "logistic",
            "params": {"lr": 0.3, "n_iters": 200},
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["predictions"] == [0, 0, 1, 1]
    assert data["train_metrics"]["accuracy"] == 1.0


def test_classification_gaussian_nb(client):
    resp = client.post(
        "/api/v1/classification/fit-predict",
        json={
            "X_train": [[-3.0, 0.0], [-2.5, 0.2], [3.0, 0.0], [2.5, -0.2]],
            "y_train": [0, 0, 1, 1],
            "model": "gaussian_nb",
        },
    )
    assert resp.status_code == 200
    assert resp.get_json()["predictions"] == [0, 0, 1, 1]


def test_classification_decision_tree_xor(client):
    resp = client.post(
        "/api/v1/classification/fit-predict",
        json={
            "X_train": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
            "y_train": [0, 1, 1, 0],
            "model": "decision_tree",
            "params": {"criterion": "entropy", "max_depth": 3},
        },
    )
    assert resp.status_code == 200
    assert resp.get_json()["predictions"] == [0, 1, 1, 0]


def test_clustering_kmeans(client):
    resp = client.post(
        "/api/v1/clustering/kmeans",
        json={
            "X": [[0.0, 0.0], [0.1, 0.1], [10.0, 10.0], [10.1, 9.9]],
            "n_clusters": 2,
            "random_state": 42,
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data["centroids"]) == 2
    assert len(data["labels"]) == 4
    assert data["labels"][0] != data["labels"][2]


def test_validation_errors_return_400(client):
    r1 = client.post("/api/v1/regression/fit-predict", data="not-json")
    assert r1.status_code == 400
    assert "error" in r1.get_json()

    r2 = client.post(
        "/api/v1/regression/fit-predict",
        json={"X_train": [[1.0, 2.0]], "y_train": [1.0, 2.0]},
    )
    assert r2.status_code == 400

    r3 = client.post(
        "/api/v1/classification/fit-predict",
        json={"X_train": [[1.0]], "y_train": [0], "model": "unknown_model"},
    )
    assert r3.status_code == 400

    r4 = client.post(
        "/api/v1/clustering/kmeans",
        json={"X": [[1.0, 2.0]], "n_clusters": 5},
    )
    assert r4.status_code == 400
