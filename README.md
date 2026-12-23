# stat-ml-from-scratch

[![CI](https://github.com/XorDu/stat-ml-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/XorDu/stat-ml-from-scratch/actions/workflows/ci.yml)

Implementación desde cero de algoritmos de Machine Learning con fundamentos estadísticos en Python y NumPy, expuestos vía API REST Flask y playground web interactivo.

## Propósito

Este proyecto certifica la implementación de modelos supervisados y no supervisados sin depender de librerías de alto nivel (`scikit-learn`, `PyTorch` o `TensorFlow`), priorizando la formulación matemática, estabilidad numérica y validación estadística:

- **Preprocesamiento y Validación (`statml/preprocessing.py`)**: `StandardScaler`, `MinMaxScaler`, `train_test_split`, `KFold`.
- **Métricas (`statml/metrics.py`)**: `mse`, `rmse`, `mae`, `r2_score`, `confusion_matrix`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_curve`, `roc_auc_score`.
- **Modelos Lineales (`statml/linear_models.py`)**: `LinearRegression` (ecuación normal OLS/Ridge L2 y descenso por gradiente con historial de pérdida) y `LogisticRegression` (sigmoide numéricamente estable, entropía cruzada binaria y regularización L2).
- **Naive Bayes (`statml/naive_bayes.py`)**: `GaussianNaiveBayes` (log-probabilidades, `var_smoothing`, `predict_proba`).
- **Clustering (`statml/clustering.py`)**: `KMeans` (inicialización `k-means++`, inercia y tolerancia de convergencia).
- **Árboles de Decisión (`statml/tree.py`)**: `DecisionTreeClassifier` (CART con `gini` y `entropy`, `max_depth`, `min_samples_split`).
- **API REST y Playground (`api/`)**: Servicio Flask con endpoints JSON validados e interfaz web minimalista en SVG puro.

## Benchmarks Reproducibles

Resultados ejecutando `python -m statml.benchmarks` sobre datasets sintéticos con semilla fija (`seed=42`):

| Modelo | Tarea | Métrica Principal | Métrica Secundaria | Tiempo (ms) |
| :--- | :--- | :--- | :--- | ---: |
| `LinearRegression (OLS)` | Regression | `R2=0.9923` | `RMSE=0.5096` | 0.78 |
| `LogisticRegression (GD)` | Classification | `Accuracy=0.9800` | `ROC-AUC=0.9996` | 81.25 |
| `GaussianNaiveBayes` | Classification | `Accuracy=0.9700` | `ROC-AUC=0.9996` | 1.07 |
| `DecisionTree (CART)` | Classification | `Accuracy=0.9900` | `ROC-AUC=0.9998` | 130.69 |
| `KMeans (k-means++)` | Clustering | `Inertia=203.9498` | `Iterations=2.0000` | 0.99 |

## Estructura del Proyecto

```text
stat-ml-from-scratch/
├── statml/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── metrics.py
│   ├── linear_models.py
│   ├── naive_bayes.py
│   ├── clustering.py
│   ├── tree.py
│   └── benchmarks.py
├── api/
│   ├── __init__.py
│   ├── app.py
│   ├── static/
│   └── templates/index.html
├── tests/
│   ├── test_preprocessing_metrics.py
│   ├── test_linear_models.py
│   ├── test_models.py
│   └── test_api.py
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Ejecución Local y Pruebas

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# Suite completa de pruebas
python -m pytest -v

# Benchmarks reproducibles
python -m statml.benchmarks

# Levantar API REST y playground web en http://127.0.0.1:5000
flask --app api.app run
```

## Despliegue con Docker

```bash
docker build -t stat-ml-from-scratch .
docker run -p 5000:5000 stat-ml-from-scratch
```

## Ejemplos de API (`curl`)

```bash
curl -s http://127.0.0.1:5000/health

curl -s -X POST http://127.0.0.1:5000/api/v1/regression/fit-predict \
  -H "Content-Type: application/json" \
  -d '{"X_train": [[1],[2],[3],[4]], "y_train": [3,5,7,9], "X_test": [[5]], "solver": "ols"}'

curl -s -X POST http://127.0.0.1:5000/api/v1/classification/fit-predict \
  -H "Content-Type: application/json" \
  -d '{"X_train": [[0,0],[0,1],[1,0],[1,1]], "y_train": [0,1,1,0], "model": "decision_tree"}'

curl -s -X POST http://127.0.0.1:5000/api/v1/clustering/kmeans \
  -H "Content-Type: application/json" \
  -d '{"X": [[0,0],[0.1,0.1],[10,10],[10.1,9.9]], "n_clusters": 2}'
```

## Licencia

MIT License — Leonardo Conde (2026).
