"""Decision Tree and SVM trainers, plus the evaluation helpers shared by all 5 models.
 
Every trainer scores its model on the held-out fold twice:
  * per window     -> accuracy, precision_abnormal, recall_abnormal, f1_abnormal, tn/fp/fn/tp
  * per recording  -> the same metrics with the prefix "rec_": the P(abnormal) of
                      all windows of one recording are averaged, then the 0.5
                      threshold gives ONE decision per recording. This is the
                      rule serve.py applies in production.
"""
from __future__ import annotations
 
import numpy as np
import pandas as pd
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

# Threshold used during the benchmark (abnormal if mean P >= 0.5). The served
# model uses its own value, serve.THRESHOLD (0.55). 
RECORDING_THRESHOLD = 0.5   

 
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
 
 
def _recording_metrics(y_true: np.ndarray, p_abnormal: np.ndarray, rec_ids: np.ndarray,
                       threshold: float = RECORDING_THRESHOLD) -> dict[str, float]:
    """Mean of the window probabilities per recording -> one decision -> metrics."""
    df = pd.DataFrame({"rec": np.asarray(rec_ids), "y": np.asarray(y_true),
                       "p": np.asarray(p_abnormal)})
    if (df.groupby("rec")["y"].nunique() > 1).any():
        raise ValueError("a recording has windows with different labels")
 
    per_rec = df.groupby("rec").agg(y=("y", "first"), p=("p", "mean"))
    pred = (per_rec["p"].to_numpy() >= threshold).astype(int)
 
    out = {f"rec_{k}": v for k, v in _metrics(per_rec["y"].to_numpy(), pred).items()}
    out["rec_n_recordings"] = int(len(per_rec))
    return out
 
 
def evaluate(y_true: np.ndarray, y_pred: np.ndarray, p_abnormal: np.ndarray,
             rec_ids: np.ndarray) -> dict[str, float]:
    """Window-level metrics (as before) + recording-level metrics (prefix rec_).
 
    y_pred is the model's own window decision; p_abnormal is its P(abnormal)
    for every window, used only for the recording-level average.
    """
    return {**_metrics(y_true, y_pred),
            **_recording_metrics(y_true, p_abnormal, rec_ids)}
 
 
def train_decision_tree(X_train, y_train, X_test, y_test, rec_test) -> dict[str, float]:
    clf = DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=config.SEED,
    )
    clf.fit(X_train, y_train)
    return evaluate(y_test, clf.predict(X_test), clf.predict_proba(X_test)[:, 1], rec_test)
 
 
def train_svm(X_train, y_train, X_test, y_test, rec_test) -> dict[str, float]:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,   # needed to average probabilities per recording (Platt scaling, slower fit)
            random_state=config.SEED,
        )),
    ])
    pipe.fit(X_train, y_train)
    return evaluate(y_test, pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1], rec_test)
 