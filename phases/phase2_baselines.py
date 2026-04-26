"""Phase 2 — Baseline Models
Trains and cross-validates 4 classical ML models:
  LogisticRegression, RandomForest, SVM, XGBoost
across all 3 objectives (cgpa_category, at_risk, career_ready).

Outputs:
  results/tables/baseline_results.csv
  results/models/baselines/<model>_<objective>.pkl  (one per model × objective)

Prerequisite: Phase 1 must have been run first.

Run:
    python phases/phase2_baselines.py
"""

from phase_utils import (
    PhaseTimer, check_prerequisites, ensure_dirs,
    load_preprocessed, set_seeds, setup_logging,
    PREPROCESSED_FILES, BASELINE_FILES,
)

logger = setup_logging("phase2")
set_seeds()
ensure_dirs()

check_prerequisites(PREPROCESSED_FILES, "Phase 2 — Baselines")

with PhaseTimer("PHASE 2 — Baseline Models (LR, RF, SVM, XGBoost)"):

    X, y_cgpa, y_at_risk, y_career_ready, feature_names, encoders = load_preprocessed()
    print(f"  Loaded: X={X.shape}, {len(feature_names)} features")
    print(f"  Objectives: cgpa_category, at_risk, career_ready")
    print()

    from src.models.baselines import run_all_baselines
    baseline_results, baseline_models = run_all_baselines(
        X, y_cgpa, y_at_risk, y_career_ready, feature_names
    )

    # ── Print summary table ───────────────────────────────────────────────────
    import pandas as pd
    from src.config import TABLES_DIR

    csv_path = TABLES_DIR + "/baseline_results.csv"
    if hasattr(baseline_results, "to_csv"):
        df_results = baseline_results
    else:
        df_results = pd.DataFrame(baseline_results)

    print("\n  === Baseline Results Summary ===")
    print(df_results.to_string(index=False))
    print(f"\n  Saved to: {csv_path}")
