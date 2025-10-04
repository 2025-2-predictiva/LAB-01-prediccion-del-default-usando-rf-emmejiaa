# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default".
# - Remueva la columna "ID".
# - Elimine los registros con informacion no disponible.
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others".
# - Renombre la columna "default payment next month" a "default"
# - Remueva la columna "ID".
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Ajusta un modelo de bosques aleatorios (rando forest).
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#
# flake8: noqa: E501
from __future__ import annotations

import gzip
import json
import os
import pickle
import time
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from math import prod

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

logger = logging.getLogger("credit_default_lab")
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%H:%M:%S"))
logger.addHandler(_handler)

INPUT_DIR = Path("files/input")
OUTPUT_DIR = Path("files/output")
MODELS_DIR = Path("files/models")

def _normalize_colname(s: str) -> str:
    return s.strip().lower().replace(" ", "").replace("_", "").replace(".", "")

def _standardize_target_and_drop_id(df: pd.DataFrame) -> pd.DataFrame:
    cols_norm = {c: _normalize_colname(c) for c in df.columns}
    target_like = None
    for c, norm in cols_norm.items():
        if norm in ("defaultpaymentnextmonth", "default"):
            target_like = c
            break
    if target_like is None:
        raise ValueError("No se encontró la columna objetivo ('default payment next month' o 'default').")
    if target_like != "default":
        df = df.rename(columns={target_like: "default"})
    id_col = None
    for c, norm in cols_norm.items():
        if norm == "id":
            id_col = c
            break
    if id_col is not None:
        df = df.drop(columns=[id_col])
    return df

def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.copy()
    if "EDUCATION" in df.columns:
        df.loc[df["EDUCATION"] > 4, "EDUCATION"] = 4
    for col in ("EDUCATION", "MARRIAGE"):
        if col in df.columns:
            df = df[df[col] != 0]
    after = len(df)
    logger.info(f"Limpieza: filas antes={before}, después={after}, removidas={before-after}")
    return df.reset_index(drop=True)

def _find_train_test_files() -> Tuple[Path, Optional[Path]]:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"No existe el directorio: {INPUT_DIR.resolve()}")
    csvs = sorted(
        list(INPUT_DIR.glob("*.csv"))
        + list(INPUT_DIR.glob("*.csv.zip"))
        + list(INPUT_DIR.glob("*.csv.gz"))
    )
    if not csvs:
        raise FileNotFoundError(
            f"No se encontraron CSV/CSV comprimidos en {INPUT_DIR.resolve()}. Debe existir al menos uno."
        )
    train_path, test_path = None, None
    for p in csvs:
        name = p.name.lower()
        if "train" in name:
            train_path = p
        elif "test" in name:
            test_path = p
    if train_path is not None and test_path is not None:
        return train_path, test_path
    if len(csvs) >= 2 and (train_path is None or test_path is None):
        return csvs[0], csvs[1]
    elif len(csvs) == 1:
        return csvs[0], None
    else:
        raise RuntimeError("No fue posible identificar archivos de train y test.")

@dataclass
class EvalResult:
    dataset: str
    precision: float
    balanced_accuracy: float
    recall: float
    f1_score: float
    def to_dict(self) -> Dict[str, float | str]:
        return {
            "dataset": self.dataset,
            "precision": self.precision,
            "balanced_accuracy": self.balanced_accuracy,
            "recall": self.recall,
            "f1_score": self.f1_score,
        }

def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }

def _confusion_matrix_dict(y_true: np.ndarray, y_pred: np.ndarray, dataset: str) -> Dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "type": "cm_matrix",
        "dataset": dataset,
        "true_0": {"predicted_0": int(tn), "predicted_1": int(fp)},
        "true_1": {"predicted_0": int(fn), "predicted_1": int(tp)},
    }

def _build_pipeline(categorical_cols: List[str]) -> Pipeline:
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
    pre = ColumnTransformer(
        transformers=[("cat", categorical_transformer, categorical_cols)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    clf = RandomForestClassifier(random_state=42, n_jobs=1)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    return pipe

def _hyperparameter_search(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    param_grid = {
        "clf__n_estimators": [50, 100, 200],
        "clf__max_depth": [None, 5, 10, 20],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
    }
    n_combos = prod(len(v) for v in param_grid.values())
    n_splits = 10
    logger.info(f"GridSearch: {n_combos} combinaciones × {n_splits} folds = {n_combos*n_splits} fits totales")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="balanced_accuracy",
        n_jobs=-1,
        verbose=2,
        refit=True,
        return_train_score=False,
    )
    t0 = time.perf_counter()
    grid.fit(X, y)
    t1 = time.perf_counter()
    logger.info(f"[CV] Mejor balanced_accuracy: {grid.best_score_:.4f}")
    logger.info(f"[CV] Mejores hiperparámetros: {grid.best_params_}")
    logger.info(f"[CV] Duración búsqueda: {t1 - t0:,.1f} s")
    return grid

def main() -> None:
    logger.info("==== Inicio del flujo ====")
    logger.info(f"scikit-learn: {sklearn.__version__}")
    logger.info(f"CPU lógicos disponibles: {os.cpu_count()}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_path, test_path = _find_train_test_files()
    logger.info(f"Archivo train: {train_path.name}")
    if test_path is not None:
        logger.info(f"Archivo test : {test_path.name}")
    else:
        logger.info("No hay test explícito; se hará split 80/20 desde el train.")

    t0 = time.perf_counter()
    df_train = pd.read_csv(train_path)
    t1 = time.perf_counter()
    logger.info(f"Leído train en {t1 - t0:,.2f} s. Filas={len(df_train):,}, Cols={len(df_train.columns)}")
    df_train = _standardize_target_and_drop_id(df_train)
    df_train = _clean_df(df_train)

    if test_path is not None:
        t0 = time.perf_counter()
        df_test = pd.read_csv(test_path)
        t1 = time.perf_counter()
        df_test = _standardize_target_and_drop_id(df_test)
        df_test = _clean_df(df_test)
    else:
        df_train, df_test = train_test_split(
            df_train, test_size=0.2, stratify=df_train["default"], random_state=42
        )
        df_train = df_train.reset_index(drop=True)
        df_test = df_test.reset_index(drop=True)
        logger.info(f"Split interno: train={len(df_train):,}, test={len(df_test):,}")

    y_train = df_train["default"].astype(int).to_numpy()
    X_train = df_train.drop(columns=["default"])
    y_test = df_test["default"].astype(int).to_numpy()
    X_test = df_test.drop(columns=["default"])
    logger.info(f"Shapes -> X_train: {X_train.shape}, y_train: {y_train.shape}, X_test: {X_test.shape}, y_test: {y_test.shape}")

    categorical_cols = [c for c in ["SEX", "EDUCATION", "MARRIAGE"] if c in X_train.columns]
    logger.info(f"Columnas categóricas: {categorical_cols}")
    pipe = _build_pipeline(categorical_cols)

    logger.info("Iniciando GridSearchCV...")
    search = _hyperparameter_search(pipe, X_train, y_train)
    model_path = MODELS_DIR / "model.pkl.gz"
    with gzip.open(model_path, "wb") as f:
        pickle.dump(search, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Modelo guardado en: {model_path.resolve()}")

    logger.info("Calculando métricas de train/test...")
    t0 = time.perf_counter()
    best_model = search.best_estimator_
    preds_train = best_model.predict(X_train)
    preds_test = best_model.predict(X_test)
    metrics_train = _compute_metrics(y_train, preds_train)
    metrics_test = _compute_metrics(y_test, preds_test)
    t1 = time.perf_counter()
    logger.info(f"Métricas calculadas en {t1 - t0:,.2f} s")

    cm_train = _confusion_matrix_dict(y_train, preds_train, dataset="train")
    cm_test = _confusion_matrix_dict(y_test, preds_test, dataset="test")

    rows_to_write = [
        {"type": "metrics", "dataset": "train", **metrics_train},
        {"type": "metrics", "dataset": "test", **metrics_test},
        cm_train,
        cm_test,
    ]
    metrics_path = OUTPUT_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        for row in rows_to_write:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info(f"Métricas (JSONL) guardadas en: {metrics_path.resolve()}")
    logger.info("==== Fin del flujo ====")

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    main()
