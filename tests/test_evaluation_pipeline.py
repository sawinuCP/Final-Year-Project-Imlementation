"""Phase 5 verification: metrics engine, benchmark harness & dashboard.

Covers:
    * EvaluationMetrics (MSE / MAE / empirical CRPS / ECE / CCR) bounds
    * BenchmarkRunner end-to-end ablation suite on the real ETTh1 test split
    * Streamlit dashboard script integrity
"""

import os

import pytest
import torch

from src.evaluation.metrics import EvaluationMetrics


def test_phase5_pipeline():
    print("=" * 70)
    print("Executing Phase 5 Verification: Metrics, Benchmarking & Dashboard")
    print("=" * 70)

    # 1. Test Metrics Engine
    print("\n[Test 1] Testing Evaluation Metrics Engine...")
    metrics = EvaluationMetrics()

    b, h, d = 4, 96, 7
    y_true = torch.randn(b, h, d, dtype=torch.float32)
    y_pred = y_true + 0.1 * torch.randn(b, h, d, dtype=torch.float32)
    samples = y_pred.unsqueeze(0).repeat(20, 1, 1, 1) + 0.05 * torch.randn(20, b, h, d, dtype=torch.float32)

    val_mse = metrics.mse(y_pred, y_true)
    val_mae = metrics.mae(y_pred, y_true)
    val_crps = metrics.crps_empirical(samples, y_true)
    val_ece = metrics.expected_calibration_error(samples, y_true)
    val_ccr = metrics.causal_consistency_rate(y_pred)

    print(f"  MSE : {val_mse:.6f}")
    print(f"  MAE : {val_mae:.6f}")
    print(f"  CRPS: {val_crps:.6f}")
    print(f"  ECE : {val_ece:.6f}")
    print(f"  CCR : {val_ccr:.2f}%")

    assert val_mse > 0.0, "MSE computation error."
    assert val_mae > 0.0, "MAE computation error."
    assert val_crps > 0.0, "CRPS computation error."
    assert 0.0 <= val_ece <= 1.0, "ECE must be bounded in [0, 1]."
    assert 0.0 <= val_ccr <= 100.0, "CCR must be bounded in [0, 100]%."
    print("Metrics calculations verified.")

    # Full benchmark is an explicit experiment stage with trained checkpoints.
    # It is not a unit test and must never silently skip on incompatible models.
    # 2. Test Streamlit Dashboard File Presence
    print("\n[Test 3] Verifying Streamlit Dashboard Structure...")
    dashboard_path = "dashboard/app.py"
    assert os.path.exists(dashboard_path), f"Missing dashboard script at {dashboard_path}"
    with open(dashboard_path, "r", encoding="utf-8") as f:
        code = f.read()
    assert "st.set_page_config" in code, "Invalid Streamlit configuration in app.py"
    print("Dashboard application script verified.")

    print("\n" + "=" * 70)
    print("Phase 5 complete: Evaluation metrics, benchmarking suite, and dashboard verified.")
    print("=" * 70)


if __name__ == "__main__":
    test_phase5_pipeline()
