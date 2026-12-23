"""Ensure repo root is on sys.path and the working directory for training scripts."""

from __future__ import annotations

import os
import sys
from itertools import islice
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def setup() -> Path:
    os.chdir(PROJECT_ROOT)
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return PROJECT_ROOT


def limit_batches(loader):
    """Optional integration-smoke batch cap; unset for research runs."""
    maximum = os.environ.get("FYP_MAX_BATCHES")
    return islice(loader, int(maximum)) if maximum else loader


def batch_count(loader) -> int:
    maximum = os.environ.get("FYP_MAX_BATCHES")
    return min(len(loader), int(maximum)) if maximum else len(loader)


def research_dataset_kwargs() -> dict:
    """Dataset settings for matched research scripts; default stays ETTh1."""
    import yaml

    path = Path(os.environ.get("FYP_DATA_CONFIG", "configs/data/etth1.yaml"))
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["data"]
    return {"root_path": cfg["raw_path"], "data_url": cfg.get("data_url"),
            "size": (cfg["seq_len"], cfg["pred_len"]), "features": cfg["features"],
            "target": cfg["target_col"], "split_policy": cfg["split_policy"]}
