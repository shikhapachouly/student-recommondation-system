"""Phase 6 — Paper Generation
Compiles all results (metrics tables, SHAP figures, plots) into
paper-ready LaTeX/markdown tables and figures.

Outputs:
  results/paper/tables/   (LaTeX tables)
  results/paper/figures/  (publication-quality figures)

Prerequisite: Phases 1–5 should have been run first so all result
              files exist. This phase will warn about any missing inputs
              but will not abort — it generates what it can.

Run:
    python phases/phase6_paper.py
"""

import os

from phase_utils import (
    PhaseTimer, ensure_dirs, setup_logging,
)
from src.config import (
    RESULTS_DIR, PAPER_DIR, PAPER_FIGURES_DIR, PAPER_TABLES_DIR,
    TABLES_DIR, SHAP_DIR, PLOTS_DIR,
)

logger = setup_logging("phase6")
ensure_dirs()

# ── Soft prerequisite check (warn, don't abort) ───────────────────────────────
expected_inputs = [
    os.path.join(TABLES_DIR, "baseline_results.csv"),
    os.path.join(TABLES_DIR, "dl_results.csv"),
    os.path.join(SHAP_DIR,),
    os.path.join(PLOTS_DIR,),
]
for path in expected_inputs:
    if not os.path.exists(path):
        print(f"  [WARN] Missing input: {path} — paper output may be incomplete.")

with PhaseTimer("PHASE 6 — Paper Generation"):

    from src.paper.generator import generate_paper
    generate_paper(RESULTS_DIR, PAPER_DIR)

    # ── List generated outputs ────────────────────────────────────────────────
    table_files  = os.listdir(PAPER_TABLES_DIR)  if os.path.exists(PAPER_TABLES_DIR)  else []
    figure_files = os.listdir(PAPER_FIGURES_DIR) if os.path.exists(PAPER_FIGURES_DIR) else []

    print(f"\n  Paper tables  ({len(table_files)})  → {PAPER_TABLES_DIR}")
    for fn in sorted(table_files):
        print(f"    {fn}")

    print(f"\n  Paper figures ({len(figure_files)}) → {PAPER_FIGURES_DIR}")
    for fn in sorted(figure_files):
        print(f"    {fn}")
