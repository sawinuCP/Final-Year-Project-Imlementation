# METR-LA real-sensor feasibility screen

This is the next research task screen after the synthetic redundant-sensor stop decision. It tests whether **real traffic-sensor observations** leave enough information in neighboring sensors when one target sensor's recent history is unavailable. The outage itself is artificial; these data do not provide natural fault labels. This is a CPU ridge pilot, not an evaluation of CausalTSF-Repair.

## Source and fixed protocol

- Traffic speeds: public [METR-LA CSV on Zenodo](https://zenodo.org/records/5146275/files/METR-LA.csv?download=1), 34,272 five-minute rows and 207 sensor columns. Local SHA-256: `5fa498de0c90f5ff9b67e7cf9654bec031a803b320a8eb13d48021b9983bec82`.
- Neighbor distances: [original DCRNN distance table](https://github.com/liyaguang/DCRNN/blob/master/data/sensor_graph/distances_la_2012.csv), local SHA-256: `a576a2a3e28dbb959be6da22688e24dd1b246b81264595e129147c256cd53de5`. The [DCRNN repository](https://github.com/liyaguang/DCRNN) defines the 12-step, one-hour traffic forecasting task.
- Chronological split: first 70% train, next 10% validation, final 20% test. This script never uses test observations for preprocessing or scoring. The validation period is divided into early selection and a later audit separated by a 24-step lookback+horizon gap.
- Lookback and horizon: 12 steps each. Raw zero or nonfinite readings are treated as missing. Input channels are forward-filled from the past; initial missing values use training-only means. Scaling uses training-only mean and standard deviation. Windows with any missing future target readings are excluded from **all** routes. This conditional scoring needs to be reported in later studies too.
- Candidate targets: first eight CSV columns meeting training-only ≤10% missingness and ≥5 mph standard deviation, with six graph-nearest eligible neighbors (≤15% training missingness). This deterministic pilot screens a small subset; it is not a claim about all 207 sensors.
- Models: fixed-alpha (100) multioutput ridge for all routes, trained on the same chronological windows. The normal route sees 12 historical steps of target plus six neighbors. The outage route masks the target at every historical step **after training**. Another ridge is trained with only the six neighbors. A train-mean constant forecast is the floor. Metrics are target-standardized MSE and raw speed MAE.
- Early validation pass rule, fixed before scoring: neighbor-only MSE ≤0.75× constant MSE; full-model target-outage MSE ≥1.5× full-model normal MSE; neighbor-only MSE below full-model outage MSE. Among passing targets, select the lowest early neighbor/constant ratio. Only that selected target is evaluated on later validation. The 20% test period stays unopened.

The implementation and exact masks are in `scripts/screen_metr_la_feasibility.py`; the local output is `runs/metr_la_feasibility.json` (ignored by Git). The run needs both downloaded files under `data/raw/` and has no GPU requirement.

## Results

All eight training-eligible candidates passed the **early** feasibility rule. Selection chose target sensor **773869**, with 7.84% missing training readings. Its six nearest eligible sensors are `761003`, `773904`, `718204`, `773953`, `717572`, and `773906`.

| Route for sensor 773869 | Early validation MSE | Separated later validation MSE | Later speed MAE |
|---|---:|---:|---:|
| Full model, normal history | 0.392 | **0.361** | 3.620 mph |
| Full model, target history masked at inference | 0.732 | **0.575** | 5.021 mph |
| Other six sensors only, trained without target history | 0.392 | **0.375** | 3.766 mph |
| Constant training mean | 1.975 | **1.454** | 8.154 mph |

Early validation contains 922 valid target windows; later validation contains 1,121. Later outage error is **1.59×** normal full-model error, while the neighbor-only model is only slightly worse than the full normal model and far better than the constant forecast. This passes the intended recoverability gate on real observations. It shows a possible *task setup* for research; it does not show a model has detected or repaired a naturally occurring fault. The full model's reliance on target history despite nearly equal neighbor-only accuracy is an empirical shortcut-like behavior under this artificial outage, not proof of causal shortcut identification.

## Fixed fault screen after recoverability

I added `scripts/screen_metr_la_faults.py` before examining fault scores. It uses the selected target and six neighbors above. Three target-history faults are checked on **early validation** in a fixed order: a two-step (10-minute) lag, a +5 mph calibration offset, then a sensor stuck at the first value of the 12-step input window. The first fault that raises the full model's early MSE by at least **1.5×** is chosen for one later-validation audit. Its raw detector predicts historical target speed from neighbors with a train-fitted ridge model and thresholds mean squared disagreement at the upper 1% of **early ID validation**. A flagged forecast switches from the full model to the already trained neighbor-only model. Fault construction, detection and thresholding use observed history only.

| Fault | Early full-model damage ratio | Early raw AUROC | Early gated fault MSE |
|---|---:|---:|---:|
| Two-step lag | 1.081× | 0.542 | 0.414 |
| +5 mph offset | 1.087× | 0.813 | 0.422 |
| Stuck at first reading | **1.527×** | 0.479 | 0.433 |

The fixed order selected **stuck at first reading**. Its separated later-validation results were: full normal MSE **0.361**, full fault MSE **0.502** (**1.39×**, below the predeclared 1.5× confirmation rule), neighbor-only MSE **0.375**, raw-gated fault MSE **0.395**, and raw-gated normal MSE **0.360**. Later detector AUROC was **0.459**, with **4.0%** normal flags and **6.7%** fault flags. The gate improved error on a small set of costly windows even though it did not separate the fault well overall; this is not reliable fault detection.

**Decision:** recoverability passes, but none of these three faults produces a replicated, substantial failure under the fixed rule. Do **not** launch a latent-model GPU study on this METR-LA fault as if it were a validated shortcut task. Choosing a larger fault after viewing later validation would invalidate that segment for confirmation. The METR-LA test period remains sealed.

## Next decision, before another GPU run

1. The one allowed independent dataset screen is now complete on [PEMS-BAY](PEMS_BAY_FEASIBILITY.md). Its early-selected stuck fault passed later damage confirmation. Do not increase METR-LA fault magnitude or switch targets based on its already-viewed later validation scores.
2. If a task passes, adapt the latent model to fuse `Z_e` into a prediction of `Z_inv` and decode clean targets with `dec_inv` only. Compare it against the raw detector/fallback, whole-channel dropout, and neighbor-only forecast on fixed validation splits and multiple seeds. Keep final test periods sealed until design choices are frozen.
3. Use the passing PEMS-BAY task for the next bounded model comparison. If the latent method cannot beat simple robust controls there, present a narrower, defensible FYP contribution: the measured failure of covariance-based PICA and direct `Z_e` decoding, the recoverability conditions for sensor faults, and the performance of simple robust controls. A negative research result is valid when its scope and baselines are clear.

The current screen is a positive feasibility result for **one selected METR-LA target**. It is exploratory validation evidence and does not yet establish the project's claimed general OOD detection, causal intervention, calibrated output, or latency advantage.

The zero-as-missing convention is a data-cleaning assumption; it may remove true stopped-traffic observations. A final benchmark must verify the dataset's missing-value convention, report exclusion rates, and use a fixed mask policy across all compared models.
