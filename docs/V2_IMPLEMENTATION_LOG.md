# V2 implementation log and research protocol

## Checkpoint information audit and decision gates

**Previous way:** after every GPU result we had several possible explanations for the poor forecast, but no direct measurement of whether useful target information was being sent to `Z_e`. This made another representation change too speculative.

**Current way:** `scripts/diagnose_redundant_information.py` loads the saved representation checkpoints and fits a small fixed-alpha ridge probe from pooled observed-history `Z_inv`, `Z_e`, both, or the other sensors to **mean future OT**. Probes fit on subsampled training windows and score on separated later validation; no test labels or GPU retraining are used. For seeds 42/43, current-model later-validation MSE is `Z_inv` **0.500/0.510**, `Z_e` **0.385/0.400**, combined **0.373/0.388**, other-sensor input control **0.399/0.399**. In the no-PICA checkpoints, `Z_inv` is **0.351/0.355** and combined is **0.329/0.328**. These are mean-target linear probes, not full-horizon model scores. They indicate accessible target information in `Z_e` and poorer access in the current `Z_inv`; they do not identify a causal factor.

The next experiments, resource links, fixed screening thresholds and stopping rules are written in [research decision plan](RESEARCH_DECISION_PLAN.md). The immediate implementation priority is a matched full-horizon combined-latent route, sensor-only route and proxy-dropout baseline. Another Colab run should occur only after those comparisons are wired and smoke checked.

## Redundant-sensor Colab study: representation loses recoverable signal

**Previous way:** the synthetic positive control had passed a local ridge feasibility screen, but the full proposed representation had not been tested on it. The experiment manifest also wrote the default ETTh1 hash at the end of every non-verify run, even when a different dataset was configured.

**Current evidence:** I checked the user-provided `causaltsf_redundant_control_results.zip` (ZIP CRC passes). Both full runs used commit `edf696e`, Tesla T4, seeds 42/43, 20 Stage 1 and 15 Stage 2 epochs, the replacement proxy, masked OT history, and the same fixed later-validation 1,201 windows. Their verify logs report 53 passed, 1 skipped. The generated-data manifest and pilot agree on synthetic CSV SHA-256 `90c865fa3c47b1bbe42b7d20d49f4e79e8ffedac40c029682589f0ec2531e46e`; each full-run manifest incorrectly says `f18de3...` (ETTh1) because of the runner bug. The local regenerated CSV has a different byte hash under its local package versions, but refitting its PICA axis matches the saved axis (absolute dot product approximately 1); the analysis below uses that matched direction. The final manifest write now hashes the configured data path. Existing ZIP manifests remain historical and should be read with this correction.

| Later-validation OT MSE (lower is better) | Seed 42 | Seed 43 |
|---|---:|---:|
| Proxy-only control, ID / inverted proxy | 0.226 / 4.628 | 0.232 / 4.471 |
| Other-sensors-only control, ID and inverted proxy | 0.462 | 0.417 |
| Proxy + other sensors control, ID / inverted proxy | 0.300 / 3.213 | 0.298 / 3.397 |
| Current PICA + consistency, ID / inversion / no cue | 1.212 / 1.784 / 1.468 | 1.233 / 1.674 / 1.463 |
| No PICA + consistency, ID / inversion / no cue | 0.335 / 1.817 / 0.726 | 0.360 / 1.764 / 0.798 |
| PICA without consistency, ID / inversion / no cue | 1.219 / 2.374 / 1.705 | 1.219 / 1.742 / 1.576 |

**Interpretation:** this is a genuinely recoverable *synthetic* outage under the simple controls: the inverted proxy badly hurts proxy-using models while other sensors retain predictive information. The current representation is worse than the no-PICA ablation by about 3.6× in normal OT MSE in both seeds and far worse than the other-sensors-only control. PICA reduces inversion MSE slightly relative to no PICA, but neither is competitive with the 0.42–0.46 other-sensor control. Removing consistency changes normal MSE very little here; this differs from the earlier ETTh1 study, so its benefit is task-dependent under these budgets. These runs compare representations **without** a live detector or repair, so they do not measure a self-repair effect.

The saved PICA `u_spur` direction has sizable loadings on the proxy, HULL, MUFL and OT (absolute values 0.452, 0.433, 0.473, 0.460). On the locally generated, train-standardized clean data, its score correlates -0.949 with OT and -0.895/-0.880 with HULL/MUFL. Removing that direction leaves only about 0.121 of OT's original unit variance in the projected OT channel. Since PICA is fitted to covariance differences between the first and second halves of training time, its “spurious” label does **not** establish that this direction is noncausal. This diagnostic shows it contains substantial shared target information; it does not by itself prove how much of the final error comes from each training component.

**Next research decision:** pause monitor/projector experiments on this control until representation quality is repaired. First add a measured route that preserves the redundant sensor signal (the existing identity/no-PICA variant is the reference), and diagnose where useful future-OT information lands in `Z_inv` and `Z_e`. Compare a sensor-informed projection and the full-input identity route with equal budgets and explicit ID, inversion, and no-cue scores. Require a candidate to approach the other-sensor control under inversion without sacrificing normal accuracy before integrating a live gate. The task is suitable for mechanism tests, but success here alone would still not establish real-world causal self-healing. Keep test splits unused during design.

## Controlled redundant-sensor positive control prepared

**Previous way:** ETTh1 and the ETTm2 pilot both failed the complete target-sensor-loss recoverability gate under simple forecasters. Running the proposed repair there would conflate method failure with information that is unavailable in the inputs. The existing ETTm2 CSV has 69,681 lines including the header and SHA-256 `db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd`. At the user's request, I retried the official public download directly with `Invoke-WebRequest`, without Chrome. Its hash matched exactly; I removed only the redundant retry copy and kept the verified dataset.

**Current way:** `scripts/generate_redundant_sensor_control.py` deterministically generates seven hourly channels from a seasonal slow state. OT and two other sensors measure that state with independent noise and persistent sensor bias. The structure is explicitly known; the CSV is a **synthetic positive control**, not a real dataset or evidence of causal discovery. `configs/data/redundant_sensor_control.yaml` fixes the same 96-step lookback/horizon and chronological hourly 12/4/4-month split. The generated file hash is `e19c7a31d542baf0c6fc9368eb5e0457bfeda227963e89fdfcb8e51a42968fa3` for seed 2026. Only training and validation are used in the following screen.

The same fixed ridge feasibility gate now passes: all-input ID OT MSE **0.429**, all-input OT-outage MSE **1.504**, other-sensor-only MSE **0.475**, and constant-zero MSE **1.455** on later validation. The outage hurts the normal model by 3.51× while other sensors retain useful forecast information. This validates the *task setup*, not the CausalTSF-Repair method. The synthetic generator and this screening outcome must be presented as a positive control alongside the failed ETTm2 real-data screen, never as independent real-world confirmation.

The matched research scripts now accept a dataset configuration through `--data-config` for `--phase research-next`; default ETTh1 behavior is unchanged. A one-epoch/two-batch local smoke completed verification, recoverability training, and all three representation variants on the generated CSV. Its model scores are wiring checks only. [Run_Redundant_Control_Colab.ipynb](../notebooks/Run_Redundant_Control_Colab.ipynb) clones `v2-impls`, generates the CSV, checks the ridge gate again, trains seeds 42 and 43 with full budgets, and downloads one result ZIP. **The full GPU run has not been executed.** The notebook does not yet evaluate the live monitor or repair against raw-gated and no-repair controls; those are later acceptance gates before a self-repair claim.

## Independent ETTm2 feasibility gate

**Previous way:** the ETTh1 replacement-proxy task masked OT history, and other observed channels predicted future OT poorly. The sensor-loss repair hypothesis therefore lacked a recoverable target. The previous fault screen used the same ETTh1 model and did not solve this information problem.

**Current way:** I added a quarter-hour ETT split (`34,560 / 11,520 / 11,520` rows) and [ETTm2 configuration](../configs/data/ettm2.yaml). `scripts/screen_ettm2_feasibility.py` downloads the official second-station CSV when needed, fits train-only scaling, and trains three simple ridge forecasters: all history, target history only, and other sensors only. It uses 96 history steps, a 96-step horizon, and the most recent 24 input steps for ridge features. The first quarter of validation selects regularization; later validation, after a lookback-plus-horizon gap, measures the fixed screen. It never reads ETTm2 test data. The data hash is `db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd`. The CSV and JSON outputs are Git-ignored. A local network restriction required downloading the public CSV in Chrome and copying it into `data/raw/`; the script's normal Colab/network path remains available.

The gate set before these runs required (a) other-sensor MSE at most 80% of constant-zero MSE, and (b) zeroing target history to increase the all-input model's MSE by at least 25%. Both targets met **damage** but failed **recoverability**:

| ETTm2 96-step target | All-input ID MSE | All-input target-outage MSE | Other-sensor-only MSE | Constant-zero MSE | Gate |
|---|---:|---:|---:|---:|---|
| OT | 0.128 | 0.396 | 0.897 | 0.404 | Fail: other sensors worse than constant |
| HUFL | 0.193 | 0.682 | 1.243 | 1.078 | Fail: other sensors worse than constant |

HUFL was a *secondary exploratory check* after observing strong HUFL/HULL correlation (0.813) in **training** data. Its failure shows that pairwise contemporaneous correlation did not guarantee a useful 96-step recovery forecast. This is a ridge-model screen, not a theorem that no deep model could recover these targets. It gives no basis to spend GPU time on the current complete-outage task. The only confirmed cross-dataset result here is a negative feasibility finding; ETTm2 has **not** been used to validate CausalTSF-Repair itself.

**Next decision:** move to a benchmark with documented redundant measurements or construct a controlled multivariate data-generating process with a known recoverable target and shortcut mechanism. First verify the task with simple forecasting controls using training/validation only, then freeze the protocol and run the proposed method. Keep the ETTm2 test split untouched and do not claim these screening numbers as final model performance.

## Fixed recoverable sensor-fault screen, seeds 42 and 43

**Previous way:** the most damaging shift inverted the synthetic proxy cue. A simple raw statistic detected it perfectly, and removing the cue beat the informed latent projector. Complete proxy loss was poorly recoverable from other ETTh1 channels. Neither situation gave a convincing test of distinctive self-repair.

**Current way:** `scripts/screen_recoverable_sensor_shifts.py` replays the two full current-representation checkpoints with three fixed changes to the observed proxy: half gain, +0.5 standardized-unit offset, and a six-step lag. This screen did not tune their magnitudes after viewing their scores. Half gain and offset have exact known inverses, so the information in the proxy remains available. The script applies each inverse to the *changed input* as a recoverability check. It compares no intervention, the existing training-inversion projector, cue zeroing, and a single raw-input gate calibrated on early ID validation. All scores use the separated later validation segment. These faults remain synthetic; the screen is development evidence, not an independent study.

| Fault, no-intervention OT MSE | Seed 42 | Seed 43 | Raw gate flags |
|---|---:|---:|---:|
| Normal proxy | 0.189 | 0.193 | 0% |
| Half gain | 0.199 | 0.210 | 96.3% |
| +0.5 offset | 0.239 | 0.239 | 0% |
| Six-step lag | 0.185 | 0.199 | 0% |

The known inverse restores normal-proxy error for half gain and offset in both seeds, confirming that these two faults preserve proxy information. But their forecast damage is small to moderate, and the six-step lag barely hurts. The inversion-trained projector scores about 0.32–0.34 OT MSE across these conditions, including normal inputs, so it **does not transfer** to these faults. The raw gate identifies half gain but then cue zeroing makes error worse (about 0.251/0.274). It misses the offset altogether. This screen rules out these exact faults and controls as evidence for the proposed self-repair mechanism. It does not rule out a different, well-specified repair method.

**Research decision:** do not run a larger GPU study on these same proxy faults. The next essential milestone is a new task setting with independent redundant target information and a realistic sensor failure that causes a substantial model error while leaving the target recoverable. Specify the failure, detector, fallback, evaluation metrics and simple controls *before* looking at its validation results. Then train and compare across seeds and an independent dataset/holdout. The project's current self-healing, general OOD, calibrated uncertainty and sub-2 ms claims remain unverified. See [research status and remaining work](RESEARCH_STATUS_AND_REMAINING_WORK.md) for the plain-language completion plan.

## Second-seed replication and current research decision

I ran the full single-cell notebook myself on Colab's Tesla T4 for seed 43 and downloaded `causaltsf_research_next_seed43_results.zip`. The ZIP passed its CRC check. The manifest records commit `cc50d9b`, the same data/configuration/shortcut hashes as seed 42, 20 Stage 1 epochs, 15 Stage 2 epochs, replacement proxy with masked OT history, and no quick-run cap. Verification reported 48 passed and one skipped. All scores below use the later ETTh1 **validation** segment; no test split was used. The 48-step circular shift was selected during development.

| Representation and condition (OT MSE) | Seed 42 | Seed 43 |
|---|---:|---:|
| Current, ID | 0.189 | 0.193 |
| No PICA, ID | 0.240 | 0.249 |
| No consistency, ID | 1.196 | 1.216 |
| Current, circular shift | 0.189 | 0.210 |
| No PICA, circular shift | 0.243 | 0.211 |
| No consistency, circular shift | 0.991 | 1.029 |
| Current, inversion transfer | 0.687 | 0.808 |
| No PICA, inversion transfer | 1.341 | 0.750 |
| No consistency, inversion transfer | 2.294 | 6.424 |

**What repeats:** removing consistency severely worsens ID OT forecasting and the synthetic shifts in both seeds. A new CPU-only checkpoint diagnostic, `scripts/diagnose_representation_states.py`, measured later-validation forecast-latent error RMS of 1.26/1.15 for current, 1.47/1.63 for no PICA, and 4.54/3.11 for no consistency (seeds 42/43). The no-consistency future latent also grew much larger than current. This suggests a training stability or scale problem under the fixed budget; the diagnostic does not establish the causal reason. PICA improves **ID OT** MSE in both seeds, but no PICA has better ID **all-channel** MSE (0.490/0.509 versus current 0.679/0.656). Under inversion, the no-PICA ranking reverses in seed 43. We therefore have a target-specific ID benefit, **not** a replicated PICA advantage on OOD transfer or a proof of causal disentanglement. The circular comparison is essentially tied in seed 43.

The full recoverability probe repeats the weak other-sensor result: other-sensors-only OT MSE is 0.868/1.002 (seeds 42/43), versus a constant-zero 0.490 in both; early-validation-tuned ridge from other sensors reaches 0.465 in both. Proxy-only reaches 0.098/0.099 ID OT MSE. Under these tested models, a fully absent proxy leaves too little useful information for a credible self-healing demonstration. This is model- and budget-dependent, not proof that recovery is impossible.

The CPU transfer replay on each saved current checkpoint tested an inversion-aware rank-1 projector fitted from **training** ID/inversion pairs. It reduced inversion OT MSE from 0.687 to 0.355 in seed 42 and 0.808 to 0.322 in seed 43, but applying it to ID windows raised OT MSE from 0.189 to 0.326 and 0.193 to 0.324. A raw cue first-difference detector calibrated on early ID validation scored AUROC 1.0, 0% later-validation ID flags and 100% inversion flags in both seeds. That simple gate plus cue-zero fallback reached inversion OT MSE 0.256/0.280 while preserving ID OT MSE 0.189/0.193, beating the informed projector on this synthetic shift. The projector was told the inversion family through training pairs, and the raw detector sees a conspicuous inversion. These are useful controls and negative evidence for the proposed causal repair claim.

**Decision for the next research phase:** stop treating inversion or the chosen circular shift as evidence of a general self-healing contribution. Preserve both seeds and the negative ablations. Next, predeclare a physically plausible sensor corruption where the target remains recoverable from observed channels, and compare the proposed detector/intervention against a raw-input gate, cue neutralization or retrained fallback, and no repair. Use a different dataset or genuinely untouched holdout for final confirmation; keep ETTh1 test out of method selection. If the repair cannot beat those controls without ID damage, frame the contribution as a validated representation/robustness finding under a controlled proxy protocol, with the current limitations stated explicitly. No user-operated Colab step is needed for this completed replication.

## Full matched study and transfer intervention, seed 42

I ran the single-cell Colab notebook on a Tesla T4 and imported `causaltsf_research_next_seed42_results.zip`. ZIP integrity passed. The manifest confirms commit `2e7466c`, full 20-epoch Stage 1 plus 15-epoch Stage 2 training, replacement proxy, masked OT history, and the 48-step circular protocol. The run verified 48 tests passed and one skipped. All outcomes below are on later ETTh1 validation; the circular distance was selected during development.

| Matched representation | ID OT MSE | Circular OT MSE | Inversion transfer OT MSE | No-cue OT MSE | ID all-channel MSE |
|---|---:|---:|---:|---:|---:|
| Current PICA + consistency | 0.189 | 0.189 | 0.687 | 0.256 | 0.679 |
| No PICA | 0.240 | 0.243 | 1.341 | 0.574 | 0.490 |
| No consistency | 1.196 | 0.991 | 2.294 | 1.962 | 1.151 |

The current representation beats both ablations on OT in this seed, and consistency removal makes latent forecasting unstable (final Stage 2 latent loss 15.21 versus 1.43 for current). However, the no-PICA model has better **all-channel** ID MSE than current, so the advantage is target-specific. These matched ablations support testing PICA and consistency across seeds; they do not prove causal separation. The current model remains robust to this circular movement but fails under inversion transfer. Its current ID OT MSE 0.189 is close to the earlier seed-42 checkpoint's 0.186, a useful reproducibility check.

The full seed-42 recoverability probe scored OT MSE 0.098 with proxy only, 0.203 with proxy plus other sensors, 0.868 with other sensors only, 0.490 for a constant-zero forecast, and 0.465 for the early-validation-tuned other-sensor ridge. Other-sensor recovery remains weak under these probes. The inversion proxy still contains target information in a changed form, so its failure is different from a complete outage.

`scripts/diagnose_transfer_interventions.py` is a new CPU replay on the saved current checkpoint. A simple cue first-difference energy detector, calibrated on early ID validation, achieved later-validation AUROC 1.0, 0% ID flags, and 100% inversion flags. A rank-1 forecast-latent projector fitted from *training-only* ID/inversion pairs reduced inversion OT MSE from 0.687 to 0.355, or 0.343 with beta tightening. But always applying projection raised ID OT MSE from 0.189 to 0.326. A raw-gated cue-zero fallback reached inversion OT MSE **0.256** with ID OT MSE **0.189**, outperforming the informed projector in this controlled replay. The detector is trivial for this synthetic inversion, and the projector knows that same shift family through its training pairs; this is not evidence of a general causal self-repair contribution.

**Historical next decision (now completed above):** replicate the matched representation result with seed 43 before attributing robustness to PICA or consistency. A final method claim still requires a shift where repair is needed, target signal is recoverable, and the proposed detector and intervention beat simple raw controls across seeds and at least one independent setting.

## Recoverability and matched representation study (protocol)

**Why this step:** the circular seed-42/43 model used the proxy cue, but the live detector stayed off and forced projection damaged forecasts. Zeroing the proxy caused a large error increase, yet removing a sensor may also remove the information required to predict OT. A repair claim needs evidence that other observed signals can recover the target. It also needs evidence that any robustness comes from the proposed representation rather than a simpler encoder.

**Previous way → current way:** the prior zero-cue ablation tested an already trained proxy-dependent model with its cue set to zero. That measured failure under an absent sensor but did not measure whether a forecaster trained *without* that sensor could do better. `scripts/probe_recoverability.py` now trains three 172,832-parameter channel-mixing forecasters with identical seed, optimizer, training windows and five-epoch budget: proxy only, other sensors only, and proxy plus other sensors. OT history is masked after proxy construction in every route. A constant-zero target forecast is reported. A separate regularized linear forecast uses the last 24 hours of other sensors, selects ridge strength on early validation, and scores later validation after a lookback+horizon gap. All three routes use future OT only as a training target, never to construct inputs.

The local full CPU probe for seed 43 found later-validation OT MSE 0.099 proxy only, 0.235 proxy plus other sensors, 1.002 other sensors only, and 0.490 constant zero. The other-sensor ridge achieved 0.465 after early-validation tuning. Thus this ETTh1 sensor-loss setup has **weak recoverability from the remaining channels** under these models; it is a poor candidate for claiming repair of a completely absent proxy. The MLP result is model and budget dependent, and the ridge's small improvement does not prove that no better recovery model exists. These are exploratory validation results, not an impossibility theorem or test-set result.

**Previous way → current way:** earlier comparisons used the trained current VIAE and changed its cue or projected its latent output at inference. That cannot attribute a benefit to the representation constraints because those constraints were never retrained in a matched control. `scripts/compare_representation_ablations.py` now trains three fresh VIAE/latent-PatchTST pairs from the same seed and with the same architecture, parameter count, data order, optimizer and epoch budget: current PICA plus consistency, identity projection (no PICA) plus consistency, and PICA without consistency. For no PICA, both encoder branches receive the full input; the invariant reconstruction target is the unprojected clean training window. The default model is unchanged. Each model is evaluated without a live gate or repair on ID, the prior circular shift, inversion, lagged inversion and zero cue. The inversion cases are synthetic transfer screens under the same replacement-cue protocol, not real OOD benchmarks. This study can test whether PICA and consistency explain robustness; it cannot establish causal disentanglement.

Use `scripts/run_v2_experiment.py --phase research-next --sensor-loss --cue-mode replace --shift-mode circular_shift --shift-steps 48 --seed 42` for the new study, or run the single-cell Colab notebook. The output includes `recoverability_probe.json`, `representation_ablations.json`, three representation checkpoints, verification log and manifest. `--quick` runs a one-epoch/two-batch wiring check and omits the ridge probe because a tiny training sample makes ridge output meaningless. The local quick integration passed with 48 tests passed and one skipped; its forecast scores are **not research evidence**. The notebook now runs only this study, so it does not repeat the earlier full benchmark. After the full GPU pilot, inspect ID accuracy, cue reliance and cross-shift error for all variants before deciding whether a shift and method change warrant another run. No ETTh1 test split is used for design selection.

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
