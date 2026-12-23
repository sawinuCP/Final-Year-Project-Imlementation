# Frozen PEMS-BAY final time-holdout protocol

**Freeze record:** this document and `scripts/run_pems_bay_final_test.py` must be committed before the 20% chronological test period is scored. The test is run **once** after code and source checks pass. Its scores are reported in full, including failures; no fault, seed, model, gate or threshold is selected from test results. This confirms behavior only for the previously selected PEMS-BAY sensor `400069` under controlled window-level faults.

## Question and fixed scope

For this selected target, do the development findings transfer to the later **time** holdout: full-input forecasting has the best clean accuracy but is brittle to target faults; target-history dropout and always-neighbor forecasting are strong robust controls; the two-branch and learned risk gates fail their predeclared development screens? This is an **empirical robustness/failure-analysis** study. It does not test a new causal identification or weight-repair algorithm.

- Dataset: PEMS-BAY CSV with SHA-256 `c39dc8f5f3a7f1e9e9deeab1f3fdfa7b87d2b4e45b4075d4c3bd3c62c3051ef2`; 52,116 five-minute rows and 325 sensors. DCRNN graph and the selected six neighbors are fixed by the earlier screen. No new sensor is selected.
- Raw-time split: first 70% train, next 10% validation, final 20% test. Input lookback and forecast horizon are 12 steps each. Test forecast starts at the first test timestamp and may use the **preceding 12 observed timestamps** from validation, as a real forecast would. It never sees future test targets as input. Only the 20% test forecast-start range is scored.
- Preprocessing: zeros/nonfinite values treated as missing, inputs forward-filled from the past with train-only mean fallback; scaling uses the original train period only. Windows with any missing future target reading are excluded for every model and fault route. Report scored and excluded test-window counts. This zero-as-missing convention is a limitation.
- Target and neighbors: target `400069`; graph-nearest neighbors `400372`, `402367`, `400206`, `400895`, `400586`, `400172` in the fixed order.
- Saved seed-42 and seed-43 checkpoint archive: `causaltsf_pems_bay_routes_results.zip`, SHA-256 `f73b23bd71a5d28838fa969dd39262647c102560565b084dfaefc71cad62e0ba`, generated from `v2-impls` commit `87b3e395a841691d903fd61bd2caecaed49e4c3f`. Reuse all five saved neural routes without retraining. Check source and checkpoint identity before scoring.

## Fixed scenarios and methods

Use **every** case in [the multi-fault protocol](PEMS_BAY_MULTIFAULT_AUDIT_PROTOCOL.md): normal, +0.5-SD offset, 0-to-+0.5-SD ramp, 0.5-SD Gaussian noise, one +3-SD spike, two-step lag, last-six-step stuck, full target outage and full-history stuck. Apply faults to **observed target history only** with the same fixed random seeds and operators. Neighbors and future labels remain unchanged. These are synthetic stress cases, not field-fault frequencies or continuous device events.

Replay:

1. Saved `raw_full`, `raw_target_dropout`, `neighbor_only`, `two_branch`, and `two_branch_target_dropout` routes, seeds 42/43.
2. Existing variance gate: route `raw_full` to `neighbor_only` when target-history variance is below the **early-normal validation 1st percentile**.
3. Existing neighbor-disagreement gate: train-only ridge reconstruction of target history from neighbors, with the **early-normal validation 99th percentile** threshold.
4. Existing learned risk gate: the exact `HistGradientBoostingRegressor` and eight history/forecast-disagreement features in [its frozen protocol](PEMS_BAY_RELIABILITY_GATE_PROTOCOL.md). Fit on the first half of early validation using normal/offset/noise/outage cases and future labels; calibrate on separated normal-only early validation with the `max(0, 95th percentile)` rule. Future labels never enter inference features. The final script must reproduce the previously saved development risk thresholds before test scoring.

There is no retraining or hyperparameter search for the five forecasters. The simple gate thresholds and learned risk gate are fitted **only from train/early validation** by their frozen rules. Test results do not update them.

## Primary and secondary report

For **every seed, case and route**, report target-standardized MSE, raw speed MAE and scored window count. For each gate, report normal and fault routing rates. Primary summary is **clean MSE**, **equal-weight mean fault MSE** and **worst fault MSE** over all eight non-normal cases. Also report the held-out-to-gate four-family mean/worst (ramp, spike, lag, partial stuck) to assess transfer. The equal-weight fault mean is a stress summary, **not** an estimate of real-world expected error. Report both seeds separately; two seeds are too few for a strong uncertainty claim. No CRPS, calibration, all-sensor accuracy, physical-validity or 2 ms latency claim is made.

The interpretation is fixed before test:

- If the full route wins clean but degrades under multiple faults, report the clean/robustness trade-off.
- If dropout and neighbor-only remain strong, treat them as required baselines. Do not relabel an existing simple baseline as the proposed causal method.
- If two-branch or risk-gated performance improves on test despite failed development screens, report that observation **without reversing** the development decision or selecting it as the new winner. A new independent study would be required.
- If any result contradicts development, report the contradiction and investigate only with new data or a new protocol. Never rerun or tune on the test period.

## Reproduction and remaining limits

Run `python scripts/run_pems_bay_final_test.py --archive <path-to-zip>` from the repo root after generating the local ignored screen and development JSON files. It writes ignored `runs/pems_bay_final_test.json`; the result report will give its SHA-256, repository commit, source hashes and all scores. The script refuses a mismatched source/archive or missing development audit. The final-test code must be committed before executing this command.

Even a clean test transfer confirms only **time transfer within one early-selected sensor and synthetic fault suite**. Multiple preselected targets, field-recorded failures, a faithful [SRAF-ID](https://www.mdpi.com/1424-8220/26/16/5263) comparison, an external benchmark such as [SensorFault-Bench](https://github.com/awindmann/SensorFault-Bench), and any causal/uncertainty/latency claim remain future work.
