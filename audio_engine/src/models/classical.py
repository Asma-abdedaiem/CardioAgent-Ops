"""Decision Tree and SVM trainers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    # labels=[0, 1] keeps the 2x2 shape even if a class is missing from y_pred
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_abnormal": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_abnormal": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_abnormal": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def train_decision_tree(X_train, y_train, X_test, y_test) -> dict[str, float]:
    clf = DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=config.SEED,
    )
    clf.fit(X_train, y_train)
    return _metrics(y_test, clf.predict(X_test))


def train_svm(X_train, y_train, X_test, y_test) -> dict[str, float]:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            random_state=config.SEED,
        )),
    ])
    pipe.fit(X_train, y_train)
    return _metrics(y_test, pipe.predict(X_test))