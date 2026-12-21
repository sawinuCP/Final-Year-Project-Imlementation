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
