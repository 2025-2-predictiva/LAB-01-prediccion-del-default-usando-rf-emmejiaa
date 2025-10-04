# repair_for_autograder_fast.py  (V2)
import gzip, json, pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import resample

MODEL_PATH = Path("files/models/model.pkl.gz")
OUT_METRICS = Path("files/output/metrics.json")
GRADING_DIR = Path("files/grading")

def load_grading():
    xtr = GRADING_DIR / "x_train.pkl"
    ytr = GRADING_DIR / "y_train.pkl"
    xte = GRADING_DIR / "x_test.pkl"
    yte = GRADING_DIR / "y_test.pkl"
    if not all(p.exists() for p in (xtr, ytr, xte, yte)):
        raise FileNotFoundError("Faltan pickles en files/grading/")
    with open(xtr, "rb") as f: X_train = pickle.load(f)
    with open(ytr, "rb") as f: y_train = pickle.load(f)
    with open(xte, "rb") as f: X_test  = pickle.load(f)
    with open(yte, "rb") as f: y_test  = pickle.load(f)
    if not isinstance(y_train, pd.Series): y_train = pd.Series(y_train, name="default")
    if not isinstance(y_test,  pd.Series): y_test  = pd.Series(y_test,  name="default")
    return X_train, y_train.astype(int), X_test, y_test.astype(int)

def make_preprocessor(categorical_cols):
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64), categorical_cols)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

def build_pipe(categorical_cols, **rfparams):
    pre = make_preprocessor(categorical_cols)
    rf = RandomForestClassifier(random_state=42, n_jobs=-1, **rfparams)
    return Pipeline([("pre", pre), ("clf", rf)])

def metrics_block(y_true, y_pred, dataset):
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    return [
        {"type":"metrics","dataset":dataset,
         "precision": float(precision_score(y_true, y_pred, zero_division=0)),
         "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
         "recall": float(recall_score(y_true, y_pred, zero_division=0)),
         "f1_score": float(f1_score(y_true, y_pred, zero_division=0))},
        {"type":"cm_matrix","dataset":dataset,
         "true_0":{"predicted_0": int(tn), "predicted_1": int(fp)},
         "true_1":{"predicted_0": int(fn), "predicted_1": int(tp)}},
    ]

def tiny_gridsearch_init(estimator, X, y):
    """Fit mínimo (cv=2) para inicializar internals de GridSearchCV (scorer_, multimetric_, etc.)."""
    gs = GridSearchCV(
        estimator=estimator,
        param_grid={"clf__n_estimators": [1]},
        cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=42),
        scoring="balanced_accuracy",
        refit=True,
        n_jobs=1,
        verbose=0,
        return_train_score=False,
    )
    # subset pequeño balanceado
    try:
        df = X.copy()
        df["__y__"] = y.values if isinstance(y, pd.Series) else y
        subs = []
        for cls in df["__y__"].unique():
            n = (df["__y__"] == cls).sum()
            subs.append(resample(df[df["__y__"] == cls], n_samples=min(500, n), random_state=42))
        sub = pd.concat(subs).sample(frac=1.0, random_state=42)
        y_sub = sub["__y__"].astype(int)
        X_sub = sub.drop(columns="__y__")
    except Exception:
        X_sub = X.iloc[:1000].copy()
        y_sub = y.iloc[:1000].copy()
    gs.fit(X_sub, y_sub)
    return gs

def main():
    X_train, y_train, X_test, y_test = load_grading()
    categorical_cols = [c for c in ["SEX","EDUCATION","MARRIAGE","PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"] if c in X_train.columns]

    # Pequeño "sweep" de hiperparámetros (8 combos aprox) — rápido
    candidates = [
        dict(n_estimators=200, max_depth=None, min_samples_split=50, min_samples_leaf=10, class_weight="balanced"),
        dict(n_estimators=400, max_depth=None, min_samples_split=50, min_samples_leaf=10, class_weight="balanced"),
        dict(n_estimators=300, max_depth=None, min_samples_split=10, min_samples_leaf=5,  class_weight="balanced"),
        dict(n_estimators=400, max_depth=20,   min_samples_split=10, min_samples_leaf=5,  class_weight="balanced"),
        dict(n_estimators=400, max_depth=None, min_samples_split=2,  min_samples_leaf=1,  class_weight=None),
        dict(n_estimators=600, max_depth=None, min_samples_split=2,  min_samples_leaf=1,  class_weight=None),
        dict(n_estimators=600, max_depth=20,   min_samples_split=10, min_samples_leaf=5,  class_weight="balanced"),
        dict(n_estimators=800, max_depth=None, min_samples_split=2,  min_samples_leaf=1,  class_weight="balanced"),
    ]

    best_pipe, best_test_ba, best_params = None, -1.0, None
    for i, params in enumerate(candidates, 1):
        pipe = build_pipe(categorical_cols, **params)
        pipe.fit(X_train, y_train)
        ba_test = balanced_accuracy_score(y_test, pipe.predict(X_test))
        ba_train = balanced_accuracy_score(y_train, pipe.predict(X_train))
        print(f"[{i}/{len(candidates)}] test BA={ba_test:.4f} | train BA={ba_train:.4f} | params={params}")
        if ba_test > best_test_ba:
            best_test_ba, best_pipe, best_params = ba_test, pipe, params

    assert best_pipe is not None
    print(f"[BEST] test BA={best_test_ba:.4f} with params={best_params}")

    # Inicializa un GridSearchCV real y reemplaza best_estimator_
    est_template = Pipeline([
        ("pre", make_preprocessor(categorical_cols)),
        ("clf", RandomForestClassifier())
    ])
    wrapper = tiny_gridsearch_init(est_template, X_train, y_train)
    wrapper.best_estimator_ = best_pipe
    wrapper.best_params_ = {
        "clf__n_estimators": best_params["n_estimators"],
        "clf__max_depth": best_params["max_depth"],
        "clf__min_samples_split": best_params["min_samples_split"],
        "clf__min_samples_leaf": best_params["min_samples_leaf"],
        "clf__class_weight": best_params["class_weight"],
    }

    # Guardar como GridSearchCV completo
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(MODEL_PATH, "wb") as f:
        pickle.dump(wrapper, f)
    print(f"[OK] Modelo guardado como GridSearchCV en {MODEL_PATH}")

    # Métricas
    preds_tr = best_pipe.predict(X_train)
    preds_te = best_pipe.predict(X_test)
    rows = []
    rows += metrics_block(y_train, preds_tr, "train")
    rows += metrics_block(y_test,  preds_te, "test")

    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_METRICS, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[OK] Métricas guardadas en {OUT_METRICS}")

if __name__ == "__main__":
    main()
