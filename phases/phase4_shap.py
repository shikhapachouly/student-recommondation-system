"""Phase 4 — SHAP Explainability
Computes global SHAP values for all models across all 3 objectives
and produces summary bar plots and beeswarm plots.

Outputs:
  results/shap/shap_<objective>_<model>.npy
  results/shap/shap_summary_<objective>_<model>.png
  results/shap/shap_beeswarm_<objective>_<model>.png

Prerequisite: Phase 1 must have been run first.
              (SHAP is computed on retrained models internally — no Phase 2/3 pkl dependency.)

Run:
    python phases/phase4_shap.py
"""

from phase_utils import (
    PhaseTimer, check_prerequisites, ensure_dirs,
    load_preprocessed, set_seeds, setup_logging,
    PREPROCESSED_FILES,
)
from src.config import SHAP_DIR

logger = setup_logging("phase4")
set_seeds()
ensure_dirs()

check_prerequisites(PREPROCESSED_FILES, "Phase 4 — SHAP")

with PhaseTimer("PHASE 4 — SHAP Explainability"):

    X, y_cgpa, y_at_risk, y_career_ready, feature_names, encoders = load_preprocessed()
    print(f"  Loaded: X={X.shape}, {len(feature_names)} features")
    print(f"  SHAP output dir: {SHAP_DIR}")
    print()

    from src.explainability.global_shap import run_shap_analysis
    run_shap_analysis(X, y_cgpa, y_at_risk, y_career_ready, feature_names)

    import os
    shap_files = [f for f in os.listdir(SHAP_DIR) if f.endswith(".npy") or f.endswith(".png")]
    print(f"\n  Generated {len(shap_files)} SHAP output files in {SHAP_DIR}:")
    for fn in sorted(shap_files):
        print(f"    {fn}")
