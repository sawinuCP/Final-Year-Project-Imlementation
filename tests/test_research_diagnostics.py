"""Check that disabled gates and cue interventions remain interpretable."""

import pytest
import torch

from src.evaluation.benchmark_runner import summarize_monitor_signal
from scripts.diagnose_cue_dependence import paired_summary


def test_raw_candidate_signal_is_reported_without_live_gate():
    result = summarize_monitor_signal([0.1, 0.2], [0.3, 0.4], 0.25)
    assert result["auroc"] == 1.0
    assert result["id_above_threshold_percent"] == 0.0
    assert result["shifted_above_threshold_percent"] == 100.0


def test_paired_summary_uses_same_future_target():
    target = torch.zeros(2, 3, 2)
    reference = torch.zeros_like(target)
    candidate = reference.clone()
    candidate[0, :, -1] = 1.0
    result = paired_summary(reference, candidate, target)
    assert result["windows"] == 2
    assert result["candidate_ot_mse"] == pytest.approx(0.5)
    assert result["changed_window_percent"] == 50.0
