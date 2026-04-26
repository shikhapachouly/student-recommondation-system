"""Phase 1 — Preprocess
Loads the raw dataset, cleans it, engineers leakage-free features,
derives the three targets, encodes, and saves:
  results/preprocessed/X.npy
  results/preprocessed/y_cgpa.npy
  results/preprocessed/y_at_risk.npy
  results/preprocessed/y_career_ready.npy
  results/preprocessed/feature_names.json
  results/preprocessed/encoders.pkl

Run:
    python phases/phase1_preprocess.py
"""

import json
import os
import pickle

import numpy as np

from phase_utils import PhaseTimer, ensure_dirs, set_seeds, setup_logging

logger = setup_logging("phase1")
set_seeds()
ensure_dirs()

from src.config import DATASET_PATH, PREPROCESSED_DIR

with PhaseTimer("PHASE 1 — Preprocess"):

    # ── Load ─────────────────────────────────────────────────────────────────
    print("  [1/4] Loading dataset...")
    from src.data.loader import load_dataset
    df = load_dataset(DATASET_PATH)
    print(f"       Raw shape: {df.shape}")

    # ── Clean ────────────────────────────────────────────────────────────────
    print("  [2/4] Cleaning data...")
    from src.data.preprocessor import clean_data
    df_clean = clean_data(df)

    # ── Feature engineering (leakage-controlled) ─────────────────────────────
    print("  [3/4] Engineering features (leakage-controlled)...")
    from src.data.feature_engineering import engineer_features
    df_eng = engineer_features(df_clean)

    # Verify no target-defining columns leaked into features
    from src.config import TARGET_FEATURES
    leaked = [c for c in TARGET_FEATURES if c in df_eng.columns]
    # These are still present here (removed during encode_features), so just log them
    print(f"       Target columns present before encoding (will be dropped): {leaked}")

    # ── Create targets ────────────────────────────────────────────────────────
    print("  [4/4] Creating targets and encoding features...")
    from src.data.preprocessor import create_targets, encode_features
    y_cgpa, y_at_risk, y_career_ready = create_targets(df_eng)
    X, encoders, feature_names = encode_features(df_eng)

    # Leakage assertion: none of the target-defining columns should survive encoding
    for col in TARGET_FEATURES:
        assert col not in feature_names, (
            f"DATA LEAKAGE: '{col}' survived into feature matrix! Fix before proceeding."
        )
    print(f"       Leakage check passed — all {len(TARGET_FEATURES)} target columns excluded.")

    # ── Save ──────────────────────────────────────────────────────────────────
    np.save(os.path.join(PREPROCESSED_DIR, "X.npy"), X)
    np.save(os.path.join(PREPROCESSED_DIR, "y_cgpa.npy"), y_cgpa)
    np.save(os.path.join(PREPROCESSED_DIR, "y_at_risk.npy"), y_at_risk)
    np.save(os.path.join(PREPROCESSED_DIR, "y_career_ready.npy"), y_career_ready)
    with open(os.path.join(PREPROCESSED_DIR, "feature_names.json"), "w") as f:
        json.dump(feature_names, f, indent=2)
    with open(os.path.join(PREPROCESSED_DIR, "encoders.pkl"), "wb") as f:
        pickle.dump(encoders, f)

    # ── Summary ───────────────────────────────────────────────────────────────
    unique, counts = np.unique(y_cgpa, return_counts=True)
    cgpa_dist = dict(zip(unique.tolist(), counts.tolist()))
    unique, counts = np.unique(y_at_risk, return_counts=True)
    risk_dist = dict(zip(unique.tolist(), counts.tolist()))
    unique, counts = np.unique(y_career_ready, return_counts=True)
    career_dist = dict(zip(unique.tolist(), counts.tolist()))

    print(f"\n  Results saved to: {PREPROCESSED_DIR}")
    print(f"  Feature matrix:   X={X.shape}  ({len(feature_names)} features)")
    print(f"  cgpa_category:    {cgpa_dist}  (0=Low, 1=Med, 2=High)")
    print(f"  at_risk:          {risk_dist}  (1=at-risk)")
    print(f"  career_ready:     {career_dist}  (1=ready)")
    print(f"\n  Features in model:")
    for i, fn in enumerate(feature_names, 1):
        print(f"    {i:2d}. {fn}")
