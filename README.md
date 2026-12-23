# stat-ml-from-scratch

Implementación desde cero de algoritmos de Machine Learning con fundamentos estadísticos en Python y NumPy, expuestos vía API REST Flask.

## Propósito

Este proyecto implementa modelos supervisados y no supervisados sin dependencias de librerías de alto nivel (`scikit-learn`, `PyTorch` o `TensorFlow`), priorizando la formulación matemática, estabilidad numérica y trazabilidad estadística:

- **Preprocesamiento y Validación**: `StandardScaler`, `MinMaxScaler`, `train_test_split`, `KFold`.
- **Métricas**: `mse`, `rmse`, `mae`, `r2_score`, `confusion_matrix`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_curve`, `roc_auc_score`.
- **Modelos Lineales**: `LinearRegression` (ecuación normal OLS/Ridge L2 y descenso por gradiente) y `LogisticRegression` (sigmoide numéricamente estable, entropía cruzada binaria y regularización L2).

## Estructura

```text
stat-ml-from-scratch/
├── statml/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── metrics.py
│   └── linear_models.py
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Licencia

MIT License — Leonardo Conde (2026).
