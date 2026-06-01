"""
src/utils.py — shared helpers used across all modules
"""

import os
import random
import yaml
import numpy as np
import torch
from pathlib import Path
from datetime import datetime


# ─────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────

def load_config(path="config.yaml"):
    """Load YAML config. Returns a dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Fix all random seeds for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────
# Experiment directory naming
# ─────────────────────────────────────────────

def make_run_name(cfg: dict) -> str:
    """
    Auto-generate a run name from active config settings.
    Example: run_hybrid_full_preproc_fold1_20260601_1430
    """
    loss  = cfg["loss"]["type"]
    fold  = cfg["training"]["fold"]
    p     = cfg["preprocessing"]

    preproc_tags = []
    if p["bias_correction"]: preproc_tags.append("bias")
    if p["normalization"]:   preproc_tags.append("norm")
    if p["denoising"]:       preproc_tags.append("denoise")
    if p["clahe"]:           preproc_tags.append("clahe")
    preproc = "_".join(preproc_tags) if preproc_tags else "no_preproc"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    return f"run_{loss}_{preproc}_fold{fold}_{timestamp}"


def make_experiment_dir(cfg: dict) -> Path:
    """Create and return the experiment output directory."""
    run_name  = make_run_name(cfg)
    exp_dir   = Path(cfg["output"]["experiments_dir"]) / run_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Save a copy of the config used for this run
    with open(exp_dir / "config_used.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    print(f"Experiment dir: {exp_dir}")
    return exp_dir


# ─────────────────────────────────────────────
# Device helper
# ─────────────────────────────────────────────

def get_device() -> torch.device:
    """Return CUDA if available, else CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device