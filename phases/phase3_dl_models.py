"""Phase 3 — Deep Learning Models
Trains TabNet, FT-Transformer, and SAINT across all 3 objectives.
This is the longest phase (expect 30–120 min depending on hardware).

Each model can be run individually if needed:
    python phases/phase3_dl_models.py --model tabnet
    python phases/phase3_dl_models.py --model ft_transformer
    python phases/phase3_dl_models.py --model saint
    python phases/phase3_dl_models.py          # runs all three

Outputs:
  results/tables/tabnet_results.csv
  results/tables/ft_transformer_results.csv
  results/tables/saint_results.csv
  results/tables/dl_results.csv          (combined)
  results/models/tabnet/
  results/models/ft_transformer/
  results/models/saint/

Prerequisite: Phase 1 must have been run first.

Run:
    python phases/phase3_dl_models.py [--model tabnet|ft_transformer|saint]
"""

import argparse
import os

import pandas as pd

from phase_utils import (
    PhaseTimer, check_prerequisites, ensure_dirs,
    load_preprocessed, set_seeds, setup_logging,
    PREPROCESSED_FILES,
)
from src.config import TABLES_DIR

logger = setup_logging("phase3")
set_seeds()
ensure_dirs()

check_prerequisites(PREPROCESSED_FILES, "Phase 3 — DL Models")

parser = argparse.ArgumentParser(description="Phase 3: DL Models")
parser.add_argument(
    "--model",
    choices=["tabnet", "ft_transformer", "saint", "all"],
    default="all",
    help="Which DL model to run (default: all)",
)
args = parser.parse_args()

models_to_run = (
    ["tabnet", "ft_transformer", "saint"] if args.model == "all" else [args.model]
)

X, y_cgpa, y_at_risk, y_career_ready, feature_names, encoders = load_preprocessed()
print(f"  Loaded: X={X.shape}, {len(feature_names)} features")
print(f"  Models to run: {models_to_run}")

results_frames = []

# ── TabNet ────────────────────────────────────────────────────────────────────
if "tabnet" in models_to_run:
    with PhaseTimer("PHASE 3a — TabNet"):
        from src.models.tabnet_model import run_tabnet
        tabnet_results, _ = run_tabnet(X, y_cgpa, y_at_risk, y_career_ready, feature_names)
        csv = os.path.join(TABLES_DIR, "tabnet_results.csv")
        if os.path.exists(csv):
            results_frames.append(pd.read_csv(csv))
            print(f"  Saved: {csv}")

# ── FT-Transformer ────────────────────────────────────────────────────────────
if "ft_transformer" in models_to_run:
    with PhaseTimer("PHASE 3b — FT-Transformer"):
        from src.models.ft_transformer import run_ft_transformer
        run_ft_transformer(X, y_cgpa, y_at_risk, y_career_ready, feature_names)
        csv = os.path.join(TABLES_DIR, "ft_transformer_results.csv")
        if os.path.exists(csv):
            results_frames.append(pd.read_csv(csv))
            print(f"  Saved: {csv}")

# ── SAINT ─────────────────────────────────────────────────────────────────────
if "saint" in models_to_run:
    with PhaseTimer("PHASE 3c — SAINT"):
        from src.models.saint_model import run_saint
        run_saint(X, y_cgpa, y_at_risk, y_career_ready, feature_names)
        csv = os.path.join(TABLES_DIR, "saint_results.csv")
        if os.path.exists(csv):
            results_frames.append(pd.read_csv(csv))
            print(f"  Saved: {csv}")

# ── Combine all DL results ────────────────────────────────────────────────────
if results_frames:
    # Merge any previously saved CSVs not in this run
    for name in ["tabnet", "ft_transformer", "saint"]:
        csv = os.path.join(TABLES_DIR, f"{name}_results.csv")
        if os.path.exists(csv):
            df = pd.read_csv(csv)
            if not any(df.equals(f) for f in results_frames):
                results_frames.append(df)

    combined = pd.concat(results_frames, ignore_index=True).drop_duplicates()
    out = os.path.join(TABLES_DIR, "dl_results.csv")
    combined.to_csv(out, index=False)
    print(f"\n  Combined DL results saved to: {out}")
    print(combined.to_string(index=False))
