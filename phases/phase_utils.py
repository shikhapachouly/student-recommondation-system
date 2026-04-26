"""Shared utilities for phased pipeline execution."""

import json
import logging
import os
import random
import sys
import time

import numpy as np

# Project root is one level up from this file
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    BASELINES_DIR,
    FT_TRANSFORMER_DIR,
    MODELS_DIR,
    PAPER_DIR,
    PAPER_FIGURES_DIR,
    PAPER_TABLES_DIR,
    PLOTS_DIR,
    PREPROCESSED_DIR,
    RECOMMENDATIONS_DIR,
    RESULTS_DIR,
    SAINT_DIR,
    SHAP_DIR,
    TABLES_DIR,
)

SEED = 42

# ── Directories ──────────────────────────────────────────────────────────────

ALL_DIRS = [
    PREPROCESSED_DIR, BASELINES_DIR, TABLES_DIR, SHAP_DIR, PLOTS_DIR,
    RECOMMENDATIONS_DIR, os.path.join(MODELS_DIR, "tabnet"),
    FT_TRANSFORMER_DIR, SAINT_DIR,
    PAPER_DIR, PAPER_FIGURES_DIR, PAPER_TABLES_DIR,
]


def ensure_dirs():
    for d in ALL_DIRS:
        os.makedirs(d, exist_ok=True)


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(phase_name: str, level=logging.WARNING):
    """Configure logging. Root stays at WARNING to avoid Windows deadlocks;
    the phase logger is raised to INFO."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger(phase_name)
    logger.setLevel(logging.INFO)
    return logger


# ── Seeding ───────────────────────────────────────────────────────────────────

def set_seeds(seed: int = SEED):
    np.random.seed(seed)
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except (ImportError, OSError):
        pass


# ── Prerequisite checks ───────────────────────────────────────────────────────

PREPROCESSED_FILES = [
    os.path.join(PREPROCESSED_DIR, "X.npy"),
    os.path.join(PREPROCESSED_DIR, "y_cgpa.npy"),
    os.path.join(PREPROCESSED_DIR, "y_at_risk.npy"),
    os.path.join(PREPROCESSED_DIR, "y_career_ready.npy"),
    os.path.join(PREPROCESSED_DIR, "feature_names.json"),
    os.path.join(PREPROCESSED_DIR, "encoders.pkl"),
]

BASELINE_FILES = [
    os.path.join(TABLES_DIR, "baseline_results.csv"),
]

SHAP_FILES = [
    os.path.join(SHAP_DIR, "shap_cgpa_category_XGBoost.npy"),
]


def check_prerequisites(required_files: list, phase_name: str):
    missing = [f for f in required_files if not os.path.exists(f)]
    if missing:
        print(f"\n[ERROR] Phase '{phase_name}' prerequisites missing:")
        for f in missing:
            print(f"  ✗  {f}")
        print("\nRun the preceding phase first.\n")
        sys.exit(1)
    print(f"[OK] Prerequisites satisfied for phase '{phase_name}'")


# ── Preprocessed data loader ──────────────────────────────────────────────────

def load_preprocessed():
    import pickle
    X = np.load(os.path.join(PREPROCESSED_DIR, "X.npy"))
    y_cgpa = np.load(os.path.join(PREPROCESSED_DIR, "y_cgpa.npy"))
    y_at_risk = np.load(os.path.join(PREPROCESSED_DIR, "y_at_risk.npy"))
    y_career_ready = np.load(os.path.join(PREPROCESSED_DIR, "y_career_ready.npy"))
    with open(os.path.join(PREPROCESSED_DIR, "feature_names.json")) as f:
        feature_names = json.load(f)
    with open(os.path.join(PREPROCESSED_DIR, "encoders.pkl"), "rb") as f:
        encoders = pickle.load(f)
    return X, y_cgpa, y_at_risk, y_career_ready, feature_names, encoders


# ── Timer helper ──────────────────────────────────────────────────────────────

class PhaseTimer:
    def __init__(self, phase_label: str):
        self.label = phase_label
        self.t0 = None

    def __enter__(self):
        self.t0 = time.time()
        print(f"\n{'='*60}")
        print(f"  {self.label}")
        print(f"{'='*60}")
        return self

    def __exit__(self, *_):
        elapsed = time.time() - self.t0
        mins, secs = divmod(int(elapsed), 60)
        print(f"\n[DONE] {self.label} — {mins}m {secs}s")
        print(f"{'='*60}\n")
