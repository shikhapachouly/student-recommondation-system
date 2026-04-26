"""Phase 5 — Recommendations + Visualizations
Generates personalized intervention recommendations for each student
and produces all result plots.

Outputs:
  results/reports/recommendations/  (per-student JSON/CSV recommendation reports)
  results/plots/                     (distribution, confusion matrix, feature importance plots)

Prerequisite: Phase 1 must have been run first.

Run:
    python phases/phase5_recommend_visualize.py
    python phases/phase5_recommend_visualize.py --skip-viz    # recommendations only
    python phases/phase5_recommend_visualize.py --skip-recs   # visualizations only
"""

import argparse
import os

from phase_utils import (
    PhaseTimer, check_prerequisites, ensure_dirs,
    load_preprocessed, set_seeds, setup_logging,
    PREPROCESSED_FILES,
)
from src.config import RECOMMENDATIONS_DIR, PLOTS_DIR

logger = setup_logging("phase5")
set_seeds()
ensure_dirs()

check_prerequisites(PREPROCESSED_FILES, "Phase 5 — Recommendations + Visualizations")

parser = argparse.ArgumentParser(description="Phase 5: Recommendations + Visualizations")
parser.add_argument("--skip-viz",  action="store_true", help="Skip visualization step")
parser.add_argument("--skip-recs", action="store_true", help="Skip recommendations step")
args = parser.parse_args()

X, y_cgpa, y_at_risk, y_career_ready, feature_names, encoders = load_preprocessed()
print(f"  Loaded: X={X.shape}, {len(feature_names)} features")

# ── Recommendations ───────────────────────────────────────────────────────────
if not args.skip_recs:
    with PhaseTimer("PHASE 5a — Recommendations"):
        from src.recommendations.engine import run_recommendations
        run_recommendations(X, y_cgpa, y_at_risk, y_career_ready, feature_names, encoders)

        rec_files = os.listdir(RECOMMENDATIONS_DIR) if os.path.exists(RECOMMENDATIONS_DIR) else []
        print(f"  Generated {len(rec_files)} recommendation files in {RECOMMENDATIONS_DIR}")

# ── Visualizations ────────────────────────────────────────────────────────────
if not args.skip_viz:
    with PhaseTimer("PHASE 5b — Visualizations"):
        import matplotlib
        matplotlib.use("Agg")
        from src.visualization.plots import run_visualizations
        run_visualizations(feature_names)

        plot_files = [f for f in os.listdir(PLOTS_DIR) if f.endswith(".png")] if os.path.exists(PLOTS_DIR) else []
        print(f"  Generated {len(plot_files)} plot files in {PLOTS_DIR}")
