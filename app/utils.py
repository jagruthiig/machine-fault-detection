"""
app/utils.py
============
Shared helpers used across all Streamlit pages.

Caches loaded data and models in st.session_state so Streamlit's widget
re-run loop does not reload them on every interaction.
"""

import pathlib

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import ALL_FEATURE_NAMES
from src.preprocessing import fit_scaler, scale_features


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def get_project_root() -> pathlib.Path:
    """Return the absolute path to the project root (parent of /app)."""
    return pathlib.Path(__file__).resolve().parent.parent


def get_data_dir(split: str = "features") -> pathlib.Path:
    """Return path to data/<split> directory."""
    return get_project_root() / "data" / split


def get_models_dir() -> pathlib.Path:
    """Return path to the models/ directory."""
    return get_project_root() / "models"


def get_raw_dir() -> pathlib.Path:
    return get_project_root() / "data" / "raw"


# ---------------------------------------------------------------------------
# Data readiness checks
# ---------------------------------------------------------------------------

def check_data_ready() -> bool:
    """Return True if train/val/test feature CSVs exist in data/features/."""
    feat_dir = get_data_dir("features")
    return all(
        (feat_dir / f).exists()
        for f in ["train_features.csv", "val_features.csv", "test_features.csv"]
    )


def check_raw_data_ready() -> bool:
    """Return True if at least one .mat file exists in data/raw/."""
    return any(get_raw_dir().glob("*.mat"))


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading feature data …")
def load_feature_data() -> dict:
    """Load train/val/test feature CSVs. Result is cached by Streamlit.

    Returns
    -------
    dict with keys:
        ``df_train``, ``df_val``, ``df_test``   — raw DataFrames
        ``X_train``, ``X_val``, ``X_test``       — scaled numpy arrays
        ``y_train``, ``y_val``, ``y_test``        — label arrays
        ``scaler``                                — fitted StandardScaler
        ``feature_names``                         — list of 20 feature names
        ``class_names``                           — sorted list of class labels
    """
    feat_dir = get_data_dir("features")
    df_train = pd.read_csv(feat_dir / "train_features.csv")
    df_val   = pd.read_csv(feat_dir / "val_features.csv")
    df_test  = pd.read_csv(feat_dir / "test_features.csv")

    X_train_raw = df_train[ALL_FEATURE_NAMES].values
    X_val_raw   = df_val  [ALL_FEATURE_NAMES].values
    X_test_raw  = df_test [ALL_FEATURE_NAMES].values

    scaler  = fit_scaler(X_train_raw)
    X_train = scale_features(scaler, X_train_raw)
    X_val   = scale_features(scaler, X_val_raw)
    X_test  = scale_features(scaler, X_test_raw)

    y_train = df_train["label"].values
    y_val   = df_val  ["label"].values
    y_test  = df_test ["label"].values

    class_names = sorted(set(y_train) | set(y_val) | set(y_test))

    return dict(
        df_train=df_train, df_val=df_val, df_test=df_test,
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
        scaler=scaler,
        feature_names=ALL_FEATURE_NAMES,
        class_names=class_names,
    )


@st.cache_resource(show_spinner="Loading models …")
def load_models() -> dict:
    """Load all saved .pkl model files from models/. Cached as a resource.

    Returns
    -------
    dict mapping model name → fitted estimator (or None if file not found).
    """
    models_dir = get_models_dir()
    model_files = {
        "random_forest":    "random_forest.pkl",
        "svm":              "svm.pkl",
        "knn":              "knn.pkl",
        "isolation_forest": "isolation_forest.pkl",
        "scaler":           "scaler.pkl",
    }
    loaded = {}
    for name, filename in model_files.items():
        path = models_dir / filename
        if path.exists():
            loaded[name] = joblib.load(path)
        else:
            loaded[name] = None
    return loaded


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def scale_single_window(feature_vector: np.ndarray, scaler) -> np.ndarray:
    """Scale a single 1-D feature vector using the training-set scaler.

    Parameters
    ----------
    feature_vector : np.ndarray — 1-D array of length ``n_features``.
    scaler         : fitted StandardScaler

    Returns
    -------
    np.ndarray — scaled 1-D feature vector.
    """
    return scaler.transform(feature_vector.reshape(1, -1)).flatten()


def feature_csv_to_array(df: pd.DataFrame) -> np.ndarray:
    """Extract the 20 feature columns from a DataFrame as a numpy array."""
    return df[ALL_FEATURE_NAMES].values
