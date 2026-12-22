# CausalTSF-Repair (Active-UI-TSF)

> **V2 research status:** This branch contains a controlled ETTh1 experiment
> pipeline, not a validated self-healing forecasting result. Start with the
> [V2 implementation log](docs/V2_IMPLEMENTATION_LOG.md),
> [current research status](docs/RESEARCH_STATUS_AND_REMAINING_WORK.md), and
> [research audit](reports/FYP_RESEARCH_AND_IMPLEMENTATION_AUDIT.md). Run
> `python scripts/run_v2_experiment.py --phase all --quick` for an integration
> check or use [the one-cell Colab notebook](notebooks/Run_CausalTSF_v2_Colab.ipynb)
> after pushing this branch. Quick-run metrics are not research evidence.

A research prototype for testing whether active latent representations,
uncertainty monitoring and a training-derived latent intervention improve
forecasting under a controlled shortcut shift. The accuracy, detection and
latency hypotheses are not yet established.

> The original blueprint records the initial design. The
> [v2 implementation log](docs/V2_IMPLEMENTATION_LOG.md) describes current
> behavior where it differs from that blueprint.

## Research hypothesis

LatentTSF uses a frozen pretrained autoencoder. This project tests whether an
actively trained latent constructor, a shift monitor and a targeted latent
intervention improve a controlled OOD forecasting task:

1. **Stage 1 — Active Invariant Manifold Construction (Hyper-CRIB)**
   Unfrozen **Variational Invariant Autoencoder (VIAE)** factorizing
   representations into an invariant physical channel `Z_inv` and a spurious
   environmental channel `Z_e`, trained with a **Consistency-Regularized
   Information Bottleneck (CRIB)**, a first-order **Markovian transition
   prior** (anti-Latent-Chaos), **PICA** null-space initialization, and a
   **Hypernetwork** `h_psi(beta)` that learns the whole Rate-Distortion curve
   in a single run.
2. **Stage 2 — Latent Forecasting & Experimental Gating**
   Channel-independent **PatchTST** over `Z_inv` only, with **Last-Layer
   Activation Caching**, an **Adaptive Dual-Gate MC-Dropout** engine
   (Gate 1: `S_base=10` passes → Gate 2: up to `S_max=30` passes). Calibration
   compares MC variance with environmental-latent energy and selects a
   per-window signal, or disables alarms if neither separates the synthetic
   shift. Thresholds use ID validation inputs. A Hutchinson trace experiment is present, but its
   effect on the gate is disabled by default pending validation.
3. **Stage 3 — Controlled Latent Intervention**
   Training-only clean/corrupted input pairs estimate a shortcut-sensitive
   direction in `Z_inv`. The guard uses the orthogonal projector
   `P = I - U U^T` on the predicted latent state when the monitor alarms.
   It does **not** edit decision weights. Its forecasting benefit and latency
   remain to be evaluated.

Key engineering mandates: **full FP32** everywhere, **PatchTST** backbone
(DLinear/TCN toggles), **ETTh1** pilot dataset, **Streamlit** dashboard.

## Project structure

```text
CausalTSF-Repair/
├── configs/
│   ├── data/          etth1.yaml (pilot dataset)
│   ├── model/         stage1_hyper_crib / stage2_patchtst / stage3_causal_guard .yaml
│   └── shortcuts/     sine_hum / baseline_drift .yaml
├── data/
│   ├── raw/           downloaded benchmark CSVs (git-ignored)
│   └── processed/     windowed, normalized tensors (git-ignored)
├── src/
│   ├── data_engine/   dataset_loader.py, shortcut_injector.py          [Phase 1]
│   ├── stage1_state_constructor/  pica_projector, viae_module,
│   │                  markov_prior, hypernetwork, crib_loss            [Phase 2]
│   ├── stage2_forecaster/  patchtst_module, activation_cache,
│   │                  mc_dropout_engine, hutchinson_radar              [Phase 3]
│   ├── stage3_causal_guard/  causal_guardrail, nullspace_patcher       [Phase 4]
│   └── evaluation/    metrics.py, benchmark_runner.py                  [Phase 5]
├── dashboard/         app.py (Streamlit diagnostic UI)                 [Phase 5]
├── scripts/           train_stage1.py, train_stage2.py, train_baselines.py
├── tests/             one verification file per phase milestone
├── requirements.txt
├── run_pipeline.py    unified CLI entry point
└── README.md
```

## Setup

```bash
# Python 3.11+, PyTorch 2.x (CPU or CUDA)
pip install -r requirements.txt
python run_pipeline.py --mode verify
```

## Training (checkpoints for benchmark)

Run from the **project root** (paths `checkpoints/` and `data/` are resolved automatically):

```bash
python scripts/train_stage1.py
python scripts/train_stage2.py
python scripts/train_baselines.py
```

## CLI

```bash
python run_pipeline.py --mode verify      # full verification test suite (pytest)
python run_pipeline.py --mode benchmark   # comparative benchmark -> benchmark_results.json
python run_pipeline.py --mode dashboard   # Streamlit diagnostic UI
pytest tests/ -v
```

## Verification matrix (spec Section 5)

| Phase | Component | Verification | Threshold |
| ----- | --------- | ------------ | --------- |
| 1 | Shortcut engine | `tests/test_shortcut_injector.py` | Input-only cue construction and measured train/shift correlation; forecast degradation is an empirical question |
| 2 | PICA + VIAE | `tests/test_pica_and_viae.py` | Var(Z_inv) > 0.1; smooth t-SNE |
| 2 | Hypernetwork | `tests/test_hypernetwork.py` | valid weights in < 1.0 ms for any beta |
| 3 | Latent PatchTST + gating | `tests/test_mc_dropout_gating.py` | Shape and gate smoke checks; OOD discrimination pending |
| 4 | Null-space patcher | `tests/test_nullspace_repair.py` | Algebraic projector properties; forecast benefit pending |
| 5 | Benchmarks | `scripts/run_v2_experiment.py --phase all` | Exploratory local comparisons; faithful literature baselines pending |
| 5 | Dashboard | `streamlit run dashboard/app.py` | Synthetic component demo only |

Current status: **component prototype and exploratory experiment runner**.
Stage 1, Stage 2, and local baseline training can run, but the full research
claims remain unverified. The v2 intervention projects predicted latent states
using a direction fitted on paired clean/corrupted training inputs; it does not
edit decision weights. The dashboard is a synthetic component demo. See the
v2 log for completed checks, observed failures, and remaining experiments.

## Reference literature

- **PatchTST:** Nie et al., *"A Time Series is Worth 64 Words"*, ICLR 2023 (arXiv:2211.14730)
- **LatentTSF:** Yang et al., *"From Observations to States: Latent Time Series Forecasting"*, ICML 2026
- **CRIB:** Yang et al., arXiv:2509.23494
- **Hyper-VIB:** Peng et al., arXiv:2511.15041
- **PICA/IRM:** Norman & Meir, ICLR 2026
- **Topological flow divergence:** Wu et al., arXiv:2603.17385
- **OPLoRA:** Xiong & Xie, AAAI-26
- **Causal repair:** Vares & Johnson, CauSE Workshop @ ESEC/FSE 2025
- **Conformalised Monte Carlo (MC-CP):** Bethell et al., arXiv:2308.09647
- **FOIL:** Liu et al., ICML 2024 · **InvarNet:** Zhang et al., WWW 2024
