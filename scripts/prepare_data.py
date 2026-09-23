#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/prepare_data.py
========================
One-command pipeline: raw .mat files → feature CSVs → trained models.

Usage
-----
    python scripts/prepare_data.py

Prerequisites
-------------
- Place CWRU .mat files in data/raw/ before running.
- See README.md → Dataset section for the exact 16 files to download.

What this script does
---------------------
1. Scans data/raw/ and builds a file-level catalogue.
2. Performs a file-level train / val / test split (no temporal leakage).
3. Extracts 20 features per window from each split.
4. Saves feature CSVs to data/features/.
5. Trains Random Forest, SVM, and kNN classifiers.
6. Saves all models and the scaler to models/.
"""

import sys
import io
import pathlib
import time

# Force UTF-8 output on Windows terminals that default to cp1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Ensure project root is on the path when run from any directory
_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import joblib
import numpy as np
import pandas as pd

from src.data_loader import (
    build_catalogue,
    load_mat_file,
    extract_signal,
    segment_signal,
)
from src.preprocessing import remove_dc_offset, fit_scaler, scale_features
from src.features import extract_all_features, ALL_FEATURE_NAMES
from src import models as ml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_RAW      = _ROOT / "data" / "raw"
DATA_FEATURES = _ROOT / "data" / "features"
MODELS_DIR    = _ROOT / "models"

DATA_FEATURES.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _banner(text: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {text}")
    print(f"{'=' * 60}")


def _extract_split(files: list, catalogue: pd.DataFrame, rpm: float = 1750.0) -> pd.DataFrame:
    """Extract features for all files in one split and return a DataFrame."""
    rows = []
    for fname in files:
        row = catalogue[catalogue.filename == fname].iloc[0]
        mat  = load_mat_file(str(DATA_RAW / fname))
        sig  = extract_signal(mat)
        wins = segment_signal(sig)
        wins = remove_dc_offset(wins)
        df_f = extract_all_features(wins, rpm=rpm)
        df_f["label"]    = row["label"]
        df_f["load_hp"]  = row["load_hp"]
        df_f["filename"] = fname
        rows.append(df_f)
        print(f"    {fname:12s}  ->  {len(df_f):>5,} windows  [{row['label']}  {row['load_hp']} HP]")
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()

    # ── Step 1: Validate raw data ──────────────────────────────────────────
    _banner("Step 1 / 4  — Checking raw data")
    mat_files = list(DATA_RAW.glob("*.mat"))
    if not mat_files:
        print(f"\n  ERROR: No .mat files found in '{DATA_RAW}'.")
        print("  Download the CWRU dataset files and place them in data/raw/")
        print("  See README.md → Dataset section for the 16 files to download.")
        sys.exit(1)
    print(f"  Found {len(mat_files)} .mat files in {DATA_RAW}")

    catalogue = build_catalogue(str(DATA_RAW))
    print(f"  Recognised files: {len(catalogue)}")
    print(f"  Classes: {sorted(catalogue['label'].unique())}")
    print(f"  Loads:   {sorted(catalogue['load_hp'].unique())} HP")

    if len(catalogue) < 4:
        print("\n  WARNING: Fewer than 4 recognised files.")
        print("  The split may not include all classes. Download more files.")

    # ── Step 2: File-level split ───────────────────────────────────────────
    _banner("Step 2 / 4  — File-level train / val / test split")
    train_files, val_files, test_files = ml.split_by_file(catalogue)
    print(f"  Train: {len(train_files)} files  |  Val: {len(val_files)} files  |  Test: {len(test_files)} files")

    if not test_files:
        print("\n  ERROR: Test split is empty. Not enough files per class to split.")
        print("  Make sure you have at least 3 files per fault class in data/raw/.")
        sys.exit(1)

    # ── Step 3: Feature extraction ─────────────────────────────────────────
    _banner("Step 3 / 4  — Feature extraction")
    print("  Training split:")
    df_train = _extract_split(train_files, catalogue)
    print("  Validation split:")
    df_val   = _extract_split(val_files,   catalogue)
    print("  Test split:")
    df_test  = _extract_split(test_files,  catalogue)

    df_train.to_csv(DATA_FEATURES / "train_features.csv", index=False)
    df_val.to_csv  (DATA_FEATURES / "val_features.csv",   index=False)
    df_test.to_csv (DATA_FEATURES / "test_features.csv",  index=False)

    print(f"\n  Saved to {DATA_FEATURES}/")
    print(f"    train_features.csv : {len(df_train):>6,} rows")
    print(f"    val_features.csv   : {len(df_val):>6,} rows")
    print(f"    test_features.csv  : {len(df_test):>6,} rows")

    # ── Step 4: Train and save models ──────────────────────────────────────
    _banner("Step 4 / 4  — Training classifiers")
    X_train_raw = df_train[ALL_FEATURE_NAMES].values
    X_test_raw  = df_test [ALL_FEATURE_NAMES].values
    y_train     = df_train["label"].values
    y_test      = df_test ["label"].values

    scaler  = fit_scaler(X_train_raw)
    X_train = scale_features(scaler, X_train_raw)
    X_test  = scale_features(scaler, X_test_raw)

    joblib.dump(scaler, str(MODELS_DIR / "scaler.pkl"))
    print("  Saved: models/scaler.pkl")

    for name in ["random_forest", "svm", "knn"]:
        print(f"\n  Training {name} …")
        clf  = ml.train_classifier(name, X_train, y_train)
        res  = ml.evaluate_classifier(clf, X_test, y_test)
        ml.save_model(clf, str(MODELS_DIR / f"{name}.pkl"))
        print(f"    Accuracy = {res['accuracy']:.1%}   Macro-F1 = {res['macro_f1']:.3f}")
        print(f"    Saved: models/{name}.pkl")

    # ── Summary ────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    _banner(f"Done in {elapsed:.1f} s")
    print("  All feature CSVs and models are ready.")
    print()
    print("  >>  Launch the app with:")
    print("        streamlit run app/main.py")
    print()
    print("  >>  Run the notebooks for step-by-step explanations:")
    print("       jupyter notebook")
    print()


if __name__ == "__main__":
    main()
