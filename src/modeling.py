"""Preprocessing pipelines, model definitions, search spaces and evaluation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

RANDOM_STATE = 42


def make_preprocessor(scale: bool = True, num=None, cat=None) -> ColumnTransformer:
    """Median-impute + (optionally) standardise numerics; one-hot encode categoricals.

    Rare categories (< 50 training rows) are merged into an 'infrequent' bucket and unseen
    categories at prediction time are mapped to it, so the model never fails on new values.
    """
    num = NUMERIC_FEATURES if num is None else num
    cat = CATEGORICAL_FEATURES if cat is None else cat
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                              sparse_output=True), cat),
    ])


def make_models(pos_weight: float, num=None, cat=None) -> dict[str, Pipeline]:
    """The candidate algorithms, each wrapped with its preprocessing."""
    return {
        "Baseline (majority)": Pipeline([
            ("prep", make_preprocessor(True, num, cat)),
            ("clf", DummyClassifier(strategy="prior")),
        ]),
        "Logistic Regression": Pipeline([
            ("prep", make_preprocessor(True, num, cat)),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear",
                                       random_state=RANDOM_STATE)),
        ]),
        "Logistic Regression + SMOTE": ImbPipeline([
            ("prep", make_preprocessor(True, num, cat)),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("prep", make_preprocessor(False, num, cat)),
            ("clf", RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1,
                                           random_state=RANDOM_STATE)),
        ]),
        "XGBoost": Pipeline([
            ("prep", make_preprocessor(False, num, cat)),
            ("clf", XGBClassifier(scale_pos_weight=pos_weight, eval_metric="aucpr", tree_method="hist",
                                  n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
    }


SEARCH_SPACES = {
    "Logistic Regression": {
        "clf__C": loguniform(1e-3, 1e1),
        "clf__penalty": ["l1", "l2"],
    },
    "Logistic Regression + SMOTE": {
        "smote__k_neighbors": [3, 5, 9],
        "clf__C": loguniform(1e-3, 1e1),
    },
    "Random Forest": {
        "clf__n_estimators": randint(100, 300),
        "clf__max_depth": [8, 12, 16, 24],
        "clf__min_samples_leaf": randint(1, 30),
        "clf__max_features": ["sqrt", 0.2, 0.4],
    },
    "XGBoost": {
        "clf__n_estimators": randint(200, 700),
        "clf__learning_rate": loguniform(0.02, 0.3),
        "clf__max_depth": randint(3, 10),
        "clf__min_child_weight": randint(1, 20),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__colsample_bytree": uniform(0.5, 0.5),
        "clf__reg_lambda": loguniform(0.1, 10),
    },
}


def best_f1_threshold(y_true, proba) -> float:
    """Decision threshold that maximises F1 (chosen on the validation set only)."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.nanargmax(f1[:-1])])


def evaluate(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "PR-AUC": average_precision_score(y_true, proba),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall (TPR)": recall_score(y_true, pred, zero_division=0),
        "TNR": tn / (tn + fp) if (tn + fp) else 0.0,
        "F1": f1_score(y_true, pred, zero_division=0),
        "Balanced acc.": balanced_accuracy_score(y_true, pred),
        "Threshold": threshold,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def feature_names(pipe) -> list[str]:
    return list(pipe.named_steps["prep"].get_feature_names_out())


def top_k_capture(y_true, proba, frac: float = 0.10) -> float:
    """Share of all relief cases found when reviewing the top `frac` highest-scored complaints."""
    y_true = np.asarray(y_true)
    k = max(1, int(len(proba) * frac))
    idx = np.argsort(-proba)[:k]
    return float(y_true[idx].sum() / max(1, y_true.sum()))


def results_table(rows: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).T
