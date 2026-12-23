# Fixed PEMS-BAY multi-fault CPU audit

Written before running the audit below. The goal is to **map the limits of the saved models and simple routing controls**, not to pick the most flattering fault or claim independent confirmation. The same selected PEMS-BAY target `400069`, six neighbors, 12-step history and horizon, training-only scaling, chronological split and saved seeds 42/43 are retained. Future labels and the final 20% test period remain untouched by fault construction, detection and tuning.

## Why this audit

The full-window stuck fault in the prior [route result](PEMS_BAY_ROUTES_RESULT_AND_DECISION.md) is almost perfectly detected by a simple within-window variance check. A broader set of *predeclared* input faults is needed before considering another latent architecture. [SensorFault-Bench](https://github.com/awindmann/SensorFault-Bench) separates value, timing and availability faults and reports absolute as well as relative forecast error. [SRAF-ID](https://www.mdpi.com/1424-8220/26/16/5263) already evaluates traffic forecasting under noise, drift, missingness, outage and partial stuck readings. This local audit borrows those **fault categories** but is **not a reproduction** of either paper: it uses one target sensor and the repository's existing checkpoints.

## Frozen cases, all on the target's historical input only

All magnitudes below are in **training-standardized target units**. The future target and six neighbors remain as recorded. Random noise and spike positions use a fixed seed per case; all compared forecasts see the same corrupted windows.

| Case | Operation on each 12-step target history |
|---|---|
| `normal` | No corruption |
| `offset_05` | Add +0.5 to every step |
| `ramp_05` | Add a linear 0-to-+0.5 ramp |
| `noise_05` | Add independent Gaussian noise, standard deviation 0.5 |
| `spike_3` | Add +3 at one uniformly sampled step |
| `lag_2` | Shift the target history back two steps, holding the first observed value at the start |
| `partial_stuck_6` | Hold steps 7–12 at the observed step-6 value |
| `outage_full` | Replace every target-history step with standardized zero (training mean) |
| `stuck_full` | Hold all target-history steps at the first value; retained as a known easy reference |

These are window-level stress operations, not continuous field-failure events or estimates of real fault frequency. The chosen magnitudes are fixed design settings, not severity values optimized on later validation. The suite covers distinct fault types, including mild faults that may not harm a model; their inclusion is necessary to expose false repair and normal damage. This one-target audit cannot establish broad generalization.

## Fixed controls and reporting

Replay each saved seed's `raw_full`, `raw_target_dropout`, and `neighbor_only` MLP checkpoints. Compare them with two train/early-validation-only gates that route between the full and neighbor forecasts:

1. **Variance gate:** target-history variance below the early-normal 1st percentile. This is the already measured full-stuck control; its threshold is recomputed on early normal validation.
2. **Neighbor-disagreement gate:** train-fitted ridge estimates the historical target from neighbors; threshold its per-window mean squared residual at the early-normal 99th percentile, as in the original screen.

Report for every case and both seeds: standardized MSE, speed MAE, the full-model fault/normal MSE ratio, both gate flag rates, and the always-neighbor result. Include aggregate **mean fault MSE and worst fault MSE** over the eight non-normal cases, with the list of cases visible. Do not optimize a detector threshold or route after seeing later scores. The later-validation results are exploratory because previous work already used this target and time segment. Do not open the test period for this audit.

**Decision before running:** if the full model is mainly harmed by trivial availability faults solved by always-neighbor or simple gates, there is no basis for another Colab latent-projector run on this task. If one or more nontrivial faults produce a meaningful accuracy gap, define a *new* method and evaluation protocol across the full suite, with simple controls and an independent holdout, before training. A single favorable case after this audit cannot become the final contribution by itself.
