"""
src/models.py
=============
Training, evaluation, and persistence wrappers for all ML models.

Educational notes — Data Split
--------------------------------
WHY file-level split matters:
    A single .mat recording produces hundreds of overlapping windows.
    If you split randomly AFTER windowing, consecutive windows from the same
    recording appear in both train and test sets.  Because they are nearly
    identical (50 % overlap), the model trivially memorises them, yielding
    >99 % test accuracy that COLLAPSES on any new machine.

    The correct approach: treat each source file as one indivisible unit.
    Assign entire files to train, validation, or test.  Only then create
    windows within each split.

WHY stratify by label AND load:
    Different load conditions (0–3 HP) produce different vibration amplitudes.
    A model trained only on 0 HP data may misclassify perfectly healthy 3 HP
    readings as faults because the amplitude is higher.
"""

import pathlib
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC, OneClassSVM
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASSIFIER_NAMES       = ["random_forest", "svm", "knn"]
ANOMALY_DETECTOR_NAMES = ["isolation_forest", "one_class_svm"]

TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
TEST_FRAC  = 0.15

# Default hyper-parameters — deliberately simple for educational transparency
_CLASSIFIER_DEFAULTS = {
    "random_forest": dict(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1),
    "svm":           dict(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42),
    "knn":           dict(n_neighbors=5, metric="euclidean"),
}

_ANOMALY_DEFAULTS = {
    "isolation_forest": dict(n_estimators=100, contamination="auto", random_state=42, n_jobs=-1),
    "one_class_svm":    dict(kernel="rbf", nu=0.05, gamma="scale"),
}


# ---------------------------------------------------------------------------
# File-level split
# ---------------------------------------------------------------------------

def split_by_file(
    catalogue_df: pd.DataFrame,
    train_frac: float = TRAIN_FRAC,
    val_frac: float   = VAL_FRAC,
    random_state: int = 42,
) -> tuple:
    """Assign source files to train, validation, and test splits.

    Stratification strategy (chosen adaptively):
    - **Primary**: group by ``(label, load_hp)`` — ideal when many files exist
      per class/load combination.
    - **Fallback**: group by ``label`` only — used automatically when the
      primary grouping produces strata that are too small to split (≤ 2 files
      per stratum).  This is the common case when using the standard CWRU
      download of 4 load files per fault type.

    With 4 files per class (one per load), the fallback assigns 2 to train,
    1 to validation, and 1 to test — guaranteeing that every class is
    represented in all three splits.

    Parameters
    ----------
    catalogue_df : pd.DataFrame
        File-level catalogue from :func:`data_loader.build_catalogue`.
        Required columns: ``filename``, ``label``, ``load_hp``.
    train_frac : float
        Fraction of files to assign to the training set.
    val_frac : float
        Fraction of files to assign to the validation set.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    tuple
        ``(train_files, val_files, test_files)`` — three lists of filenames.
    """
    rng = random.Random(random_state)

    # ── Choose stratification granularity ────────────────────────────────────
    # If every (label, load_hp) stratum has > 2 files we can do fine-grained
    # stratification.  Otherwise fall back to label-only grouping so that
    # the CWRU standard download (4 files/class) produces non-empty val/test.
    fine_strata = catalogue_df.groupby(["label", "load_hp"])["filename"].apply(list)
    if all(len(v) > 2 for v in fine_strata):
        strata = fine_strata
    else:
        strata = catalogue_df.groupby("label")["filename"].apply(list)

    train_files, val_files, test_files = [], [], []

    for files in strata:
        files = list(files)
        rng.shuffle(files)
        n = len(files)
        # Guarantee at least 1 file each for val and test when n >= 3.
        # e.g. n=4 → n_train=2, n_val=1, test=1
        #      n=8 → n_train=5, n_val=1, test=2
        if n >= 3:
            n_train = min(max(1, round(n * train_frac)), n - 2)
            n_val   = max(1, round((n - n_train) * (val_frac / (val_frac + (1 - train_frac - val_frac)))))
            n_val   = min(n_val, n - n_train - 1)   # leave at least 1 for test
        else:
            n_train = n
            n_val   = 0
        train_files += files[:n_train]
        val_files   += files[n_train : n_train + n_val]
        test_files  += files[n_train + n_val :]

    # De-duplicate with train having highest priority
    val_files  = [f for f in val_files  if f not in set(train_files)]
    test_files = [f for f in test_files
                  if f not in set(train_files) and f not in set(val_files)]

    return train_files, val_files, test_files


# ---------------------------------------------------------------------------
# Supervised classifiers
# ---------------------------------------------------------------------------

def train_classifier(name: str, X_train: np.ndarray, y_train: np.ndarray):
    """Instantiate and fit a supervised classifier by name.

    Parameters
    ----------
    name : str
        One of ``'random_forest'``, ``'svm'``, ``'knn'``.
    X_train : np.ndarray
        Training feature matrix (already scaled).
    y_train : np.ndarray
        Training labels.

    Returns
    -------
    Fitted scikit-learn estimator.

    Raises
    ------
    ValueError
        If *name* is not in ``CLASSIFIER_NAMES``.
    """
    name = name.lower()
    if name not in _CLASSIFIER_DEFAULTS:
        raise ValueError(f"Unknown classifier '{name}'. Choose from {CLASSIFIER_NAMES}.")

    clf_map = {
        "random_forest": RandomForestClassifier,
        "svm":           SVC,
        "knn":           KNeighborsClassifier,
    }
    clf = clf_map[name](**_CLASSIFIER_DEFAULTS[name])
    clf.fit(X_train, y_train)
    return clf


def evaluate_classifier(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Compute classification metrics on a held-out set.

    Parameters
    ----------
    model : fitted sklearn estimator
    X_test : np.ndarray
    y_test : np.ndarray

    Returns
    -------
    dict
        ``accuracy``       — float, overall accuracy
        ``macro_f1``       — float, macro-averaged F1
        ``per_class_f1``   — dict {label: f1}
        ``report``         — str, full sklearn classification_report
        ``confusion_matrix`` — np.ndarray (n_classes × n_classes)
        ``y_pred``         — np.ndarray of predictions (for further analysis)
    """
    y_pred = model.predict(X_test)
    classes = sorted(np.unique(np.concatenate([y_test, y_pred])))
    return {
        "accuracy":         float(accuracy_score(y_test, y_pred)),
        "macro_f1":         float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "per_class_f1":     dict(zip(classes,
                                     f1_score(y_test, y_pred, average=None,
                                              labels=classes, zero_division=0))),
        "report":           classification_report(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=classes),
        "class_names":      classes,
        "y_pred":           y_pred,
    }


def compare_classifiers(results: list) -> pd.DataFrame:
    """Build a summary comparison table from a list of evaluation dicts.

    Parameters
    ----------
    results : list of dict
        Each dict is the output of :func:`evaluate_classifier` with an
        additional ``'model_name'`` key.

    Returns
    -------
    pd.DataFrame
        One row per model; columns: ``model_name``, ``accuracy``, ``macro_f1``.
    """
    rows = []
    for r in results:
        row = {"model_name": r.get("model_name", "unknown"),
               "accuracy":   round(r["accuracy"], 4),
               "macro_f1":   round(r["macro_f1"], 4)}
        # Add per-class F1 columns
        for cls, f1 in r.get("per_class_f1", {}).items():
            row[f"f1_{cls.lower().replace(' ', '_')}"] = round(float(f1), 4)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Anomaly detectors
# ---------------------------------------------------------------------------

def train_anomaly_detector(name: str, X_normal: np.ndarray):
    """Fit an anomaly detector using ONLY normal (healthy) windows.

    Parameters
    ----------
    name : str
        One of ``'isolation_forest'``, ``'one_class_svm'``.
    X_normal : np.ndarray
        Feature matrix containing only windows labelled ``'Normal'``.

    Returns
    -------
    Fitted scikit-learn estimator.

    Raises
    ------
    ValueError
        If *name* is not in ``ANOMALY_DETECTOR_NAMES``.
    """
    name = name.lower()
    if name not in _ANOMALY_DEFAULTS:
        raise ValueError(f"Unknown detector '{name}'. Choose from {ANOMALY_DETECTOR_NAMES}.")

    det_map = {
        "isolation_forest": IsolationForest,
        "one_class_svm":    OneClassSVM,
    }
    det = det_map[name](**_ANOMALY_DEFAULTS[name])
    det.fit(X_normal)
    return det


def evaluate_anomaly_detector(model, X_test: np.ndarray, y_binary: np.ndarray) -> dict:
    """Evaluate an anomaly detector on a test set.

    Anomaly detectors use ``decision_function`` which returns a score where
    **lower (more negative) = more anomalous** for both Isolation Forest and
    One-Class SVM.  We negate the score so that **higher = more anomalous**,
    which matches the convention expected by ROC / PR metrics.

    Parameters
    ----------
    model : fitted sklearn anomaly detector
    X_test : np.ndarray
    y_binary : np.ndarray
        Binary labels: ``0`` = normal, ``1`` = faulty.

    Returns
    -------
    dict
        ``roc_auc``          — float
        ``pr_auc``           — float (area under precision-recall curve)
        ``false_alarm_rate`` — float (normal windows incorrectly flagged as faulty)
        ``miss_rate``        — float (faulty windows incorrectly predicted as normal)
        ``scores``           — np.ndarray of raw anomaly scores (higher = more anomalous)
        ``y_pred_binary``    — np.ndarray of binary predictions at default threshold
    """
    # Raw scores: higher value = more anomalous
    scores = -model.decision_function(X_test)

    # sklearn predict: +1 = inlier (normal), -1 = outlier (faulty)
    raw_pred = model.predict(X_test)
    y_pred_binary = np.where(raw_pred == -1, 1, 0)

    # Guard against single-class test sets
    n_unique = len(np.unique(y_binary))
    if n_unique < 2:
        roc_auc = pr_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_binary, scores))
        pr_auc  = float(average_precision_score(y_binary, scores))

    # False alarm rate: among truly normal, fraction predicted as faulty
    normal_mask = y_binary == 0
    fault_mask  = y_binary == 1
    far = (float(y_pred_binary[normal_mask].sum()) / normal_mask.sum()
           if normal_mask.sum() > 0 else float("nan"))
    miss = (float((y_pred_binary[fault_mask] == 0).sum()) / fault_mask.sum()
            if fault_mask.sum() > 0 else float("nan"))

    return {
        "roc_auc":          roc_auc,
        "pr_auc":           pr_auc,
        "false_alarm_rate": far,
        "miss_rate":        miss,
        "scores":           scores,
        "y_pred_binary":    y_pred_binary,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_model(model, path: str) -> None:
    """Persist a fitted model to disk using joblib.

    Parameters
    ----------
    model : fitted sklearn estimator
    path : str
        Destination file path (e.g. ``'models/random_forest.pkl'``).
    """
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str):
    """Load a previously saved model from disk.

    Parameters
    ----------
    path : str
        Path to the saved ``.pkl`` file.

    Returns
    -------
    Fitted sklearn estimator.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")
    return joblib.load(p)
