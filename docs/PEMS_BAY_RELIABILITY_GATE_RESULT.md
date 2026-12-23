# Reliability-gate transfer result and scope decision

The [fixed protocol](PEMS_BAY_RELIABILITY_GATE_PROTOCOL.md) was written before running `scripts/evaluate_pems_reliability_gate.py`. This CPU experiment replays saved seed-42/43 PEMS-BAY forecasters. The gate was fitted on normal, offset, noise and outage cases from the first half of early validation. A separated normal-only part of early validation calibrated its routing threshold. Ramp, spike, lag and partial-stuck cases were **not used to fit or calibrate the gate**. All scores below use the already-viewed separated later-validation period, so they remain **development**, not independent confirmation. The final chronological test period is sealed. Machine-readable results are in ignored `runs/pems_bay_reliability_gate.json`.

## Frozen screens: all failed

| Measure | Seed 42 | Seed 43 | Predeclared requirement |
|---|---:|---:|---|
| Normal full-input MSE | 0.0839 | 0.0837 | Reference |
| Normal risk-gated MSE | **0.0948** | **0.1016** | ≤1.10× full: 0.0923 / 0.0920 |
| Held-out mean risk-gated MSE | **0.1372** | **0.1325** | ≤0.95× better simple control: 0.1050 / 0.1030 |
| Held-out mean target-dropout MSE | 0.1133 | 0.1237 | Simple control |
| Held-out mean always-neighbor MSE | **0.1105** | **0.1084** | Simple control |
| Held-out worst risk-gated MSE | **0.1660** | **0.1855** | ≤1.10× neighbor worst: 0.1216 / 0.1193 |

The gate routed about **5.0%** of clean windows in the early calibration segment, but **9.0%/8.8%** of normal later-validation windows. It handled the **seen** +0.5-SD offset well (later MSE 0.109/0.109, routing 91%/91%), but transferred poorly to the unseen spike (MSE 0.166/0.185, routing 12%/11%), partial stuck (0.121/0.118, routing 15%/13%), and ramp in seed 42 (0.149, routing 32%). Routing some lag windows to neighbors also worsened the already mild lag case. The held-out worst-case score came from the spike in both seeds.

The gate's inference features use only historical target/neighbor readings, a train-fitted neighbor reconstruction, and disagreement between the two saved forecasts. Future targets were used **only to fit the gate on early validation and to score later validation**, not as inference inputs. The experiment is therefore technically valid as a supervised gate study; its failure is an empirical result, not a leakage issue.

## Decision

**Do not advance this gate or tune a replacement on the same later-validation segment.** The broad self-healing or causal-repair claim still lacks a method that beats simple robust controls. The current evidence supports a more modest final-year research contribution: a reproducible analysis of when target-channel dropout, neighbor-only forecasting and lightweight gates help or fail under controlled sensor faults, together with the documented information-loss and failed-projection findings from the original causal-latent prototype. This is an **empirical robustness/failure-analysis contribution**, not a novel causal repair algorithm.

If the dissertation must make a positive method claim, that is future work requiring a new predeclared method, multiple sensor targets or datasets, a genuinely independent fault-family/time holdout, and comparison with published traffic repair methods such as [SRAF-ID](https://www.mdpi.com/1424-8220/26/16/5263). [SensorFault-Bench](https://github.com/awindmann/SensorFault-Bench) offers a reference for clean and worst-fault reporting and fault-family transfer. Its published results are not directly comparable with this selected single-target PEMS-BAY pilot.

The immediate research task is to **freeze a defensible final report scope before opening test data**. A confirmatory test can then evaluate the fixed simple baselines and failed candidate without another round of model selection. Claim only the task, target, fault operators, split, scores and limits actually demonstrated. Treat the original blueprint's zero-delay weight repair, `Z_inv`/`Z_e` causal separation, calibrated uncertainty and general OOD recovery as unverified future directions.
