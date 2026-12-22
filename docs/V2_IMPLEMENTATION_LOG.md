# V2 implementation log and research protocol

## Decision after the second circular-cue GPU run

The seed-43 ZIP passed integrity checking. Its manifest confirms commit `1317434`, a full Tesla T4 run, `sensor_loss=true`, replacement cue, circular shift by 48, and no quick-run cap. The run's verification log reports 46 passed and 1 skipped. This is a second exploratory seed under the same validation-selected shift, not an independent held-out test.

| Later-validation result | Seed 42 | Seed 43 |
|---|---:|---:|
| Proposed deterministic ID → shifted OT MSE | 0.18594 → 0.18720 (+0.68%) | 0.22430 → 0.23787 (+6.05%) |
| Proposed zero-cue OT MSE | 0.33496 (+80.1% from ID) | 0.42268 (+88.4% from ID) |
| Channel-mixing control ID → shifted OT MSE | 0.21003 → 0.23365 (+11.25%) | 0.26385 → 0.29806 (+12.96%) |
| Raw MC / `Z_e` monitor AUROC | 0.501 / 0.533 | 0.504 / 0.545 |
| Live shifted repair rate | 0% | 0% |

Seed 43's forced deterministic beta-only intervention reduced shifted OT MSE from 0.23787 to 0.23152 (2.67%), but the saved projector raised it to 0.36055 (51.6% worse) and the training-shift projector raised it to 0.36844 (54.9% worse). Both projectors also harmed ID windows by more than 60%. The live gate was disabled and made no repairs. This agrees with seed 42's negative projector result. The channel-independent ERM had shifted OT MSE 0.45625, while proposed no-repair was 0.23778; however the latter had all-channel MSE 0.65999 versus ERM 0.59262. The T4 proposed mean latency was about 5 ms per batch in this run, above the blueprint's 2 ms goal, and these measurements are not a rigorous p95 latency benchmark.

**Research conclusion:** the trained model uses the proxy cue but is comparatively tolerant to this circular timing shift. The present monitor does not detect this shift and projection is damaging when forced. We cannot claim circular-shift self-healing, causal disentanglement, or a general OOD solution from these runs. Zeroing the cue is a much larger failure, but it also removes the main available target signal; forecasting cannot be expected to recover missing information without evidence that other channels contain it. The `Z_e` ridge probe contains some future-OT signal, while the separately trained combined route performs poorly and improves when `Z_e` is zeroed. This does not settle whether `Z_e` should be used in a better trained forecaster.

**Next work from the implementation side:** stop repeating this circular protocol. First measure whether target information remains in the other observed channels when the proxy fails, and compare matched-capacity representations (current VIAE, ablations of its constraints, and a simpler encoder) under the same training budget. Then predeclare a small, plausible, recoverable sensor-shift suite and evaluate detector, no-repair model, forced intervention, ID damage, and latency across seeds. If no shift produces both a meaningful proposed-model failure and recoverable target signal, narrow the research contribution to robustness of latent forecasting rather than self-repair. Do not select a shift solely because it maximizes failure on the current validation set or use ETTh1 test to tune it. No additional Colab run is needed until this next experiment is implemented.

## Circular pilot findings and replication setup

The full seed-42 circular replacement-cue run used the T4 and the intended `--cue-mode replace --shift-mode circular_shift --shift-steps 48 --sensor-loss` protocol. The channel-mixing control worsened from 0.2100 ID OT MSE to 0.2337 shifted (+11.25%), while the proposed model without repair changed from 0.1859 to 0.1872 (+0.68%). Calibration selected no live monitor; no repair ran. Forced original and training-shift projectors increased shifted OT error. This run does **not** support a self-healing claim.

**Previous diagnostic:** when calibration disabled the live gate, `val_monitor_metrics.json` reported AUROC 0.5 from a manufactured zero score. This described the inactive gate, but hid the candidate detectors. **Current diagnostic:** the benchmark reports raw MC and `Z_e` score AUROC/AUPRC and offline threshold rates even when the gate is disabled. A separate `scripts/diagnose_monitor_scores.py` always uses ten MC passes so candidate discrimination can be compared without gate-dependent extra passes. On the saved seed-42 checkpoint, later-validation MC AUROC was 0.501 and `Z_e` AUROC was 0.533, both weak. The live gate remains off. Offline `Z_e` threshold exceedance was 14.4% ID and 18.3% shifted; these are not live alarms.

**Previous cue check:** a low shifted OT error could mean either useful robustness or that the model did not use the cue at all. **Current cue check:** `scripts/diagnose_cue_dependence.py` compares the same checkpoint, later-validation windows and future targets with the ID cue, circularly shifted cue and zero cue. The proposed deterministic forecast scored OT MSE 0.18594 ID, 0.18720 shifted (+0.68%), and 0.33496 with the cue set to zero (+80.1%). Its OT forecast changed with RMS 0.089 under the shift and 0.350 under cue removal. The channel-mixing control scored 0.21003 ID, 0.23365 shifted (+11.25%), and 0.46558 with no cue (+121.7%). Thus the proposed model **uses** the proxy but tolerates this particular temporal movement better than the mixing control. A zero cue is an absent-sensor intervention, not a trained missing-sensor input. This evidence does not identify a causal invariant representation.

These diagnostics run automatically under `--phase all`; `--phase cue-diagnostic` runs them from existing checkpoints. The Colab notebook is now set to seed 43 with the same protocol and includes both JSON artifacts. This is an exploratory replication because the 48-step shift was picked after examining validation. If seed 43 repeats the pattern, the next method decision is whether to study this as a robustness result or design and predeclare a different sensor disruption where the proposed model actually fails. Do not describe projection as effective on this circular protocol.

## Circular replacement-cue pilot (design record)

`--cue-mode replace --shift-mode circular_shift --shift-steps 48 --sensor-loss` starts a new training protocol. The ID proxy cue replaces HUFL and is built from observed OT history; the model's OT history is then masked. OOD circularly shifts that cue by 48 steps. Each window's cue values, energy and circular first-difference energy are preserved exactly, while time alignment changes. No future target enters the cue. This is a synthetic proxy-sensor scenario, not a claim about a real missing OT sensor.

A five-epoch CPU preflight gave a channel-mixing control later-validation OT MSE 0.203 ID and 0.250 shifted (23.1% worse). Two simple raw marginal energy scores each had later-validation AUROC about 0.50. Exploratory offsets 12, 24, 48 and 72 gave approximately 5.5%, 14.9%, 23.1% and 22.4% degradation. **The 48-step distance was selected after viewing validation**, so this is development evidence, not independent confirmation. More capable raw temporal detectors may still identify the shift. The full one-epoch/two-batch CPU smoke completed; its metrics are wiring checks only.

The Colab notebook now retrains every model under this protocol. The full pilot must establish whether the trained proposed model actually fails under the shift, whether its latent monitor detects it, and whether projection improves OT without ID damage. If those fail, report the negative result and revise the method without tuning on ETTh1 test data.

## Follow-up experiment after the first full Colab run

### Paired intervention ablation on the second Colab checkpoint

`scripts/compare_interventions.py` compares the same later-validation windows with beta tightening alone, the saved projector alone, both together, and a direction fitted from **training-only** ID-versus-shifted forecast pairs. It reports OT MSE and the share of windows improved or worsened. The training-shift direction is an informed upper bound on direction selection, not a causal oracle or a deployable detector. The script runs in `--phase all` or `--phase interventions` with existing checkpoints.

On the full `27439d6` checkpoint imported from the second Colab ZIP, shifted OT MSE was 0.2532 without intervention. Beta alone reduced it to 0.2360 (6.8% improvement; 77.3% of windows improved). The saved projection alone raised it to 0.3156 (24.6% worse), and beta plus saved projection raised it to 0.2896 (14.4% worse). Even the training-shift direction raised shifted OT MSE to 0.3271 when projected alone. On normal windows, beta alone improved OT MSE by 4.7%, but both projectors damaged it substantially. These are deterministic paired ablations, not the stochastic MC guard's exact runtime behavior. They isolate the projection as the immediate problem and do not justify a claim of causal repair.

The separate-channel cue also failed to establish a shortcut failure in the channel-mixing control: shifted OT MSE changed from 0.2069 to 0.2023 (2.2% better). Therefore the next research design should establish a meaningful, measurable shortcut failure before optimizing repair. The model's own shifted OT error rose, but that alone is insufficient to show a general shortcut-learning gap.

`scripts/probe_shortcut_stress.py` is a separate **sensor-loss preflight**. It builds the cue from observed OT history, then masks that OT history from the model's input. The future target is never used in cue construction. A channel-mixing ERM model trained on this ID setting scored later-validation OT MSE 0.205 with the ID cue, 0.414 without the cue, and 1.241 after cue inversion: a 506% shifted increase. This establishes that the controlled scenario can induce cue reliance for this baseline, but it does **not** show that the proposed framework repairs it. It is a synthetic sensor-loss claim, not a natural distribution-shift claim. Run it alone with `--phase stress`; it also runs in `--phase all`.

The full runner now accepts `--sensor-loss` and the Colab notebook enables it for the next experiment. All models are retrained under this protocol. The benchmark compares no repair, beta tightening alone (implemented as an identity projection after high-beta reforecast), and beta plus the saved projector on the same validation setting. This is a new controlled experiment, so its scores must be compared within the run rather than directly against the previous unmasked model scores. The earlier projection remains an ablation, not the assumed solution.

The fresh `--phase all --quick --sensor-loss` CPU run completed end to end, including the new stress, intervention and beta-only benchmark outputs. Its 41 passing tests and one skipped research-dependent test check implementation wiring; the one-epoch/two-batch numbers cannot establish efficacy. The Colab ZIP for this protocol is named `causaltsf_sensor_loss_results.zip`.

### Controls after the full sensor-loss run

The full `702e55b` T4 run confirmed cue reliance in the channel-mixing control (shifted OT MSE 1.692 versus ID 0.210). In the proposed model, shifted OT MSE was 0.789 without repair, 0.694 with beta only, and 0.496 with the saved beta-plus-projection guard. The detector's synthetic-shift AUROC was 1.0, with 100% shifted flags and 1.17% normal flags. This is a controlled sensor-loss finding, not general OOD detection. A channel-independent ERM scored shifted OT MSE 0.449, below the repaired model, and the T4 guard latency exceeded 10 ms.

The next benchmark now includes **cue neutralization**: when the existing gate flags a window, set the cue-bearing channel to zero and reforecast, counting the extra work in latency. This is a simple fallback control, not a causal repair. It also includes a **training-shift projector** fitted from paired ID/shifted *training forecast states*. The deterministic ablation of this direction scored shifted OT MSE 0.151, but the live-gated version must be measured because that ablation did not use MC dropout. Both variants are evaluated on normal and shifted windows; normal-condition damage matters.

The notebook now accepts a `RUNS` list of `(seed, shift_mode)` pairs and stores each run separately. `inversion` is the original synthetic break. `frequency_only` changes the sine frequency without flipping the OT-derived cue sign; it is a milder second mechanism and may not cause a meaningful shortcut failure. Keep it as a negative/transfer check rather than promising repair on it. Do not use the ETTh1 test split for choosing among these variants.

The new live controls were first run locally on the **same trained checkpoint** from the `702e55b` sensor-loss ZIP, without retraining. Under the matched inversion shift, no-repair OT MSE was 0.789, cue neutralization 0.802, beta-only 0.697, the original projector 0.496, and the training-shift projector **0.151** (80.8% lower than no repair). Normal OT MSE for the training-shift projector was 0.150 versus 0.151 without repair. The projector uses knowledge of the *same synthetic inversion* on training windows, so this is a controlled intervention result, not an unseen-shift or causal guarantee. CPU timings from this replay must not be compared with the T4 timings in the ZIP.

A transfer replay with the inversion-trained projector and the same checkpoint, but a `frequency_only` test shift, scored OT MSE 0.135 without repair and 0.115 with transfer projection. The channel-mixing control moved only from 0.210 to 0.219, so this alternative is not a meaningful shortcut-failure test. The original projector scored 0.263 and cue neutralization 0.687 in this replay. These results favor the training-shift direction over the original clean-versus-ID direction but call for multiple seeds and an alternative **damaging** shift before a research claim.

### Delayed-inversion transfer and simple controls

The next OOD mode, `lagged_inversion`, inverts a 24-step-delayed observed-OT cue rather than the current-time cue. It uses only observed history. On the **existing seed-43 trained inversion model**, later-validation channel-mixing OT MSE rose from 0.247 (ID) to 1.405 (delayed inversion). The proposed model's shifted OT MSE was 0.778 without repair. Its inversion-trained shift projector transferred **without refitting**, reaching 0.193; the original projector reached 0.250 and a robust OT fallback reached 0.529. This is transfer *within an inversion family*, not a new dataset or unknown causal mechanism.

Simple raw cue-channel statistics expose a major limitation of the detection claim. The squared first-difference energy of the observed cue channel, thresholded on ID validation and selected on a separate segment, reached later-validation AUROC 1.0 and 100% detection with 0% false alarms on **both** inversion and delayed inversion. The raw detector plus robust OT fallback scored 0.529 shifted OT MSE on the delayed replay. The raw detector plus the same training-shift projector scored **0.19246**, essentially equal to the latent-gated projector's **0.19255**. These replays used CPU, so their latency must not be compared with the T4 run. On these synthetic shifts, latent MC monitoring has not shown added value over a cheap raw detector. The projector remains the more promising component, subject to independent shifts, seeds, and baselines.

The first full T4 run (`v2_seed_42`, commit `71924fa`) completed, but later validation detection was near chance (AUROC 0.507; 1.9% shifted versus 2.0% normal windows flagged). Repair slightly increased shifted MSE (0.670380 to 0.670446), while standard ERM scored 0.472109. The combined latent route helped all-channel MSE but hurt OT MSE under shift. These are negative findings for the current hypothesis, not a reason to hide the run or delete `Z_e`.

The next experiment changes the *question's measurement* before trying more complex repairs:

| Issue in first full run | Current experiment change | Why |
|---|---|---|
| Cue was added to OT, the target's own observed channel | Add the cue to HUFL (channel 0); reject a cue configured on OT | The target history stays intact, so the model must choose whether to exploit the separate cue. |
| All-channel MSE could conceal OT failure | Record OT MSE/MAE and ERM's shifted OT degradation | The shortcut hypothesis must first show a meaningful failure on the forecast target. |
| Channel-independent ERM cannot use a cue in HUFL to forecast OT | Train a channel-mixing MLP control on the same ID windows and report its OT shift degradation | A zero OT effect for channel-independent PatchTST is structural, so the mixing control tests whether the separate cue is usable. |
| Detector selected on the same first validation half used for thresholds | Set thresholds on the first quarter, select MC or `Z_e` on a separated later segment within the first half, and evaluate on the later half | This exposes detector selection overfitting; a selection AUROC below 0.60 disables repair. |
| Projector was only checked algebraically | Measure how much ID-to-shift latent energy remains after projection and how much clean future-OT probe information remains | A valid projector can still remove the wrong direction or preserve nearly all shortcut leakage. |

The one-cell notebook still runs the complete experiment. **Retrain all models from scratch** after this cue change; old checkpoints and ZIPs are not comparable as model inputs. Keep the first ZIP as the negative baseline. The next full run remains exploratory until several seeds and a second shift/dataset confirm it. The repository's `projection_diagnostic.json` uses a simple training-fitted mean-OT ridge probe; it is an information check, not proof of causality.

The new one-epoch/two-batch CPU wiring check passed. In this tiny check the channel-independent PatchTST had 0% OT change under the off-target cue, while the channel-mixing control had a 10.3% OT MSE increase. Its detector and projector results are unstable and must not be treated as research findings.

This document explains what changed on `v2-impls` in plain language. It records **engineering checks separately from research results**. The project still asks whether a latent forecaster can detect and reduce error after an input shortcut breaks. A successful code run does not answer that question by itself.

## Current phase status

| Phase | Goal | Status and evidence |
|---|---|---|
| 0. Define the method | Decide what the intervention changes and what counts as evidence | **Specified for this version:** a training-derived orthogonal **latent-state** projection. It does not edit neural network weights. Claims and slides must be brought into line with this choice. |
| 1. Make the shortcut experiment valid | Use only information available at forecast time | **Implemented and checked.** Injector takes `X` only. Focused tests pass. On ETTh1, the sampled ID cue/future-OT correlation is 0.937 train, 0.866 validation, 0.796 test; the shifted cue has roughly the opposite sign. These correlations show a usable controlled sensor-artifact stress test, not proof of a naturally occurring causal shortcut. |
| 2. Make the intervention mathematically real | Measure a shortcut-sensitive direction and project it out | **Implemented and algebraically checked.** Paired clean/artifact **training** windows give a rank-1 direction in `Z_inv`; `P = I - UUᵀ` is saved with Stage 1. Tests check symmetry, idempotence, annihilation and preservation of an orthogonal direction. Forecast benefit is **unverified**. |
| 3. Make a repeatable run | One command for verification, training, benchmark and artifacts | **Wired and CPU-smoke tested.** `scripts/run_v2_experiment.py` runs stages in order. The one-epoch/two-batch smoke trained fresh checkpoints and produced a benchmark. It is **not a research result**. |
| 4. Validate monitoring and repair | Detect OOD without excessive false alarms, then improve OOD error | **Open.** The gate now acts per window and reports AUROC/AUPRC on a later validation segment. The latest two-batch smoke selected MC variance from calibration (AUROC 0.592 there), but later validation AUROC was 0.490 with 0% alarms in either group. Repair did not run. These results do not support detection or repair; radar remains diagnostic (`gamma=0`). |
| 4a. Check where useful signal lives | Compare `Z_inv`, `Z_e`, and both as forecast inputs | **Exploratory probes added.** A ridge probe predicts mean future OT. A separate equal-parameter PatchTST comparison forecasts the full horizon with `Z_inv` alone or `Z_inv + Z_e`, selecting an epoch on early validation and comparing on later validation. The one-epoch/two-batch route smoke favored `Z_inv` alone on later validation, but this undertrained checkpoint cannot settle whether useful signal lives in `Z_e`. |
| 5. Complete the dissertation-quality study | Multiple seeds, strong baselines, ablations, calibration, GPU latency | **Open.** Current baselines are local approximations, not official FOIL/InvarNet/LatentTSF reproductions. No valid sub-2 ms, calibration, or superiority claim is established. |

## Previous way → current way → why

| Area | Previous way | Current way | Reason |
|---|---|---|---|
| Synthetic cue | `inject_shortcut(X, y=future_Y)`; the training and benchmark loops supplied the answer when constructing the input | `inject_shortcut(X)` derives the artifact from the **observed history** only. Passing `y` raises a `TypeError`. | Future labels are unavailable when a real forecast is made; using them invalidated the experiment. |
| ETTh1 split | Approximate proportional 60/20/20 over all 17,420 rows | Fixed 8,640 / 2,880 / 2,880 chronological rows (12/4/4 benchmark months); the extra rows are unused | Makes the study protocol explicit and closer to standard ETT comparisons. Ratio splitting remains available when explicitly requested. |
| Patcher | SVD of four-dimensional `Z_e`, then arbitrary diagonal scaling of a 16-dimensional identity | Fit a direction from clean/corrupted **`Z_inv` pairs**, then apply a symmetric, idempotent rank-1 projector in the same `Z_inv` space | The previous matrix was generally not an orthogonal projector and had no justified map between spaces. The new operator has a testable meaning. |
| Role of `Z_e` | The previous code encoded `Z_e`, but the forecaster took only `Z_inv`; the patcher used `Z_e` to build a diagonal matrix applied to `Z_inv` | The main forecaster still takes only `Z_inv`. A separate route probe tests whether `Z_e` contains useful future-target information | Neither version automatically recovers useful physical signal placed in `Z_e`. That must be measured before deciding whether to use or suppress it. |
| Repair behavior | Re-encode at high beta but forecast from the old latent sequence; claim weight patch | On an alarm, re-encode at high beta, reforecast, then project the predicted latent state before ok ok thendecoding. Master weights stay unchanged. | Makes beta actually affect the forecast and states precisely what is modified. The extra pass counts toward measured repair time. |
| Stage 1 Markov prior | Markov-prior network contributed to loss but its weights were omitted from the optimizer | Its parameters are optimized and saved in the Stage 1 checkpoint | Previously the transition model was random and fixed. |
| Monitoring | MC variance threshold plus an unvalidated trace-based threshold reduction; a single alarm could affect a batch | MC variance and `Z_e` energy thresholds use ID validation windows; calibration compares their synthetic-shift AUROCs and selects a signal or disables the gate if neither clears 0.55. Alarms and repairs apply per window. The trace estimator is diagnostic (`gamma=0`). | Avoid batch cross-talk and make the detector choice measurable. Selection on a small calibration sample can overfit; later validation AUROC and false alarms must confirm it. |
| Benchmark | At most 15 batches; invented Gaussian predictive samples, “CRPS” and “causal consistency” printed as if validated | Full validation evaluation by default after a calibration/evaluation gap; quick runs cap batches. Output reports MSE, MAE, timing, per-window alarm/repair rates, AUROC and AUPRC. No invented probabilistic/physical metric is reported. | Metrics must be computed from defensible distributions and domain constraints before claiming calibration or physical validity. |
| Baseline naming | Local IRMv1 code called “FOIL/InvarNet”; local frozen AE called LatentTSF | Output names them “IRMv1-PatchTST” and “local frozen-AE baseline” | These implementations are not faithful reproductions of the published methods. |
| Verification | Benchmark test silently skipped on incompatible checkpoints | Unit suite covers components; the explicit benchmark phase fails on missing/incompatible v2 checkpoints | A skipped test cannot prove the benchmark works. |
| Dashboard | Random weights and synthetic data presented with fake intervals/repair logs; missing fields could crash | Clear demo warning, actual fields, observed target-like channel and no invented exact annihilation claim | Prevents a synthetic UI from being mistaken for empirical evidence. |

## How to run

From the repository root with Python 3.11+ and installed `requirements.txt`:

```powershell
python scripts/run_v2_experiment.py --phase verify
python scripts/run_v2_experiment.py --phase diagnose
python scripts/run_v2_experiment.py --phase routes --run-dir runs/v2_seed_42
python scripts/run_v2_experiment.py --phase all --quick --run-dir runs/v2_smoke
python scripts/run_v2_experiment.py --phase all --seed 42 --run-dir runs/v2_seed_42
# Only after design choices and thresholds are frozen:
python scripts/run_v2_experiment.py --phase final-test --seed 42 --run-dir runs/v2_seed_42
```

`--quick` trains one epoch and at most two batches per loader. It checks wiring only. Omit it for a real run. Repeat full runs with independent seeds; keep all `runs/v2_seed_*/` folders. `--phase all` compares models on **validation**, not test. The runner stores fresh checkpoints, data/config hashes, training logs, shortcut diagnostics, `latent_route_probe.json`, `forecast_route_comparison.json`, `val_results.json`, `val_monitor_metrics.json` and `val_summary.json`. Use `--phase final-test` once after the design is frozen; it writes the corresponding test files. `data/raw/ETTh1.csv` is downloaded automatically if absent. Both data and `runs/` are Git-ignored.

The ridge route probe fits only on training windows, selects its ridge strength on ID validation windows, and reports both ID and shifted **validation** scores. It predicts the mean future OT. The full-horizon PatchTST route comparison gives `Z_inv`-only and combined routes the same forecaster parameter count and training budget, then evaluates them on a later validation segment after a lookback+horizon gap. It also evaluates the combined route with `Z_e` zeroed. These checks can reveal useful signal or overreliance in `Z_e`, but cannot prove causal disentanglement. A prior exploratory smoke viewed ETTh1 test scores while developing the probe, so ETTh1 is no longer a pristine confirmatory holdout for this design decision. Use another dataset or a predeclared new holdout for final independent confirmation.

### Google Colab

Open [Run_CausalTSF_v2_Colab.ipynb](../notebooks/Run_CausalTSF_v2_Colab.ipynb), choose a GPU runtime and run its single code cell. It clones the GitHub `v2-impls` branch, installs requirements, runs the phases in order on **validation data** and downloads a ZIP of `runs/`. **Push the branch to GitHub before using the notebook**; a local branch cannot be cloned by Colab. Set `QUICK=True` to check integration and `QUICK=False` for a full run. Record the GPU type from `manifest.json`. A single full seed is exploratory; multiple seeds and ablations are required for final claims. Run `--phase final-test` separately only after model choices are frozen.

## What the current quick run showed

The CPU smoke used one epoch and two batches per training/evaluation loader. It verified that Stage 1, Stage 2, local baselines, both route probes and benchmark can run with fresh v2 checkpoints. It **did not** show useful repair. Calibration selected MC variance (AUROC 0.592 on its small calibration segment). On the later validation segment, the selected monitor scored AUROC 0.490 and AUPRC 0.477 on 64 ID and 64 shifted windows; the gate flagged 0% in each group. Repaired and no-repair shifted MSE were identical (0.8812). The full-horizon route smoke gave later shifted OT MSE 0.355 for `Z_inv`-only and 0.559 for the combined route; zeroing `Z_e` in the combined route gave 0.355. These are unstable undertrained results, not a reason to discard `Z_e`. CPU time cannot establish a GPU latency target. See `runs/v2_final_smoke/` locally; this folder is intentionally not committed.

## Decisions still needed before the final experiment

1. **Information routing:** with fully trained encoders, compare the implemented equal-parameter `Z_inv`-only and combined full-horizon forecasters. Add a `Z_e`-only route if combined performance warrants it. If `Z_e` carries stable predictive signal, improve Stage 1 or retain it through a justified path. Do not zero it blindly.
2. **Detector:** evaluate MC variance, `Z_e` energy, their combination and the radar against synthetic ID/OOD labels at *window* level. Inspect AUROC, AUPRC, false alarms and, for streaming data, detection delay. Current per-window gate and metrics are implemented, but not validated on full training runs.
3. **Intervention:** measure OOD MSE/MAE before and after projection, ID damage, and an oracle shortcut direction. Validate that the learned direction transfers to the future latent forecasts. If it does not, revise the operator or report a negative result.
4. **Representation:** measure temporal coherence, collapsed dimensions, shortcut leakage into `Z_inv`, target information retained, and beta sensitivity. Do not infer causal disentanglement from reconstruction error.
5. **Baselines:** add a naive/DLinear baseline and a faithful or clearly documented LatentTSF and FOIL comparison. Match data splits, tuning budgets and seeds. The local IRMv1 model must never be labeled FOIL.
6. **Uncertainty/latency:** use real observation-space forecast samples before reporting CRPS or intervals. Benchmark synchronized GPU p50/p95 and separate full-pipeline from repair-only time.
7. **Ablations/generalization:** run no PICA, no consistency, no Markov, fixed beta, no gate, no projection, and random/oracle direction. Repeat on another dataset and shift mechanism if time permits.

The report and presentation should describe the current version as **a controlled, training-intervention-based latent repair hypothesis**. It is not yet a general causal self-healing result, and the current false-alarm outcome is part of the research evidence rather than something to hide.
