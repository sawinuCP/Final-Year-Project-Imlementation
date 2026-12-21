# CausalTSF-Repair: research and implementation audit

**Review date:** 21 December 2026
**Scope:** repository as found, the two PPRS slide decks (including slide notes), four speech/viva Markdown files, the draft report, framework image, and the repository blueprint. No implementation code was changed for this review.

## 1. Executive assessment

The project has a credible *research question*: can a latent forecaster resist a deliberately broken shortcut, detect that failure, and make a useful low-cost intervention? The present repository is a component prototype, not yet evidence that this question has been answered. It has modules for a PICA-style projection, a two-channel VAE, latent PatchTST, MC dropout, a trace estimator, and a runtime intervention. However, the experimental shortcut leaks future targets into the input; the intervention is not the orthogonal null-space weight repair described in the slides; existing checkpoints are incompatible with current code; and the benchmark and key scientific tests do not run. The dashboard contains simulated or invented evidence and currently references missing result fields.

**Recommendation:** keep the three-stage idea as a hypothesis, narrow the causal and safety claims, repair the experiment design first, then build a small reproducible ETTh1 study. Only extend to other datasets and real-time claims after the core experiment works. Do not use the current figures, confidence bands, or “zero delay / guaranteed causal repair” wording as final results.

## 2. Intended project and success criteria

Across the [submitted slides](../../presentation/PPRS_submitted.pptx), [explanatory slides](../../presentation/PPRS_explainable.pptx), [draft dissertation](../../presentation/PPRS_Report_So_Far.docx), [framework](../../presentation/CausalTSF-Repair_Framework.png), speech files, and [blueprint](../CausalTSF-Repair_%20Engineering%20Implementation%20Plan%20%26%20Technical%20Blueprint.md), the intended pipeline is:

1. **Prevent:** learn a temporally coherent representation, with an invariant channel `Z_inv` and an environment-dependent channel `Z_e`, without manually assigned environment labels. PICA, a VIAE, a Markov transition prior, consistency regularization, and a beta-conditioned hypernetwork are proposed.
2. **Monitor:** forecast future `Z_inv` with PatchTST, use MC dropout to estimate disagreement, and adapt a gate using a latent dynamics statistic.
3. **Repair:** on detected shift, suppress the identified shortcut influence and decode the revised forecast without iterative retraining.

The documents expect chronological ETTh1 experiments, then ETTm1/Electricity/Weather, matched baselines (ERM PatchTST, LatentTSF, an invariant learner), ablations, MSE/MAE, probabilistic calibration, detection quality, and measured latency. The slides specify hypotheses of improved OOD error (including a 25% target), an 80% shift-detection target, and a sub-2 ms *repair* target. These are **targets**, not achieved results. The report adds clinical aspirations but explicitly places credentialed ICU datasets beyond the primary evaluation. Its geometry-aware stochastic flow proposal is also outside the implemented three-stage path; it should be separated as future work.

The documents conflict on whether Stage 3 edits **decision weights** or **predicted latent states**, and on whether Gate 2 uses 30 or 130 passes. The viva notes identify these conflicts. Freeze a single mathematical specification before further implementation. “Active/unfrozen” currently describes Stage 1 training; it does not mean the deployed encoder updates continuously.

## 3. What is in the repository

| Area | Present | What has actually been verified |
|---|---|---|
| Data | ETTh1 loader, standardization, chronological splitting, synthetic shortcut injector | Unit shapes and train-only scaler behavior. `data/raw` has no ETTh1 CSV in this checkout. |
| Representation | covariance-difference eigenvectors, two encoders/decoders, Markov KL, consistency KL, beta-conditioned FiLM | Construction and gradient/shape smoke tests on synthetic tensors. No demonstrated invariant/shortcut identification on held-out real data. |
| Forecast/monitor | channel-independent latent PatchTST, cached head features, MC dropout, trace estimator | Shape and threshold logic. No measured OOD detection curve or calibrated predictive interval. |
| Intervention | diagonal scaling of some latent coordinates at test time | Shape test only. The tests do not demonstrate an orthogonal projector, shortcut annihilation, preservation, or forecast improvement. |
| Evaluation/UI | benchmark runner, metrics, Streamlit dashboard | Benchmark smoke test skips; dashboard is a synthetic demo and has runtime field errors. |

Command run: `python -m pytest tests -q -rs -p no:cacheprovider` using local Python 3.11.9 / PyTorch 2.6 CPU. Result: **36 passed, 3 skipped**. The benchmark skip reports an `ActiveVIAE` state-dict architecture mismatch (`d_inv=8` in the checkpoint versus 16 in current code, among other renamed modules). The other skips are the OOD uncertainty spike and ERM degradation tests. Thus the green suite is useful for component smoke checks, but it is not scientific validation. Existing `checkpoints/*.pt` files are present; they are stale for this implementation. The tracked blueprint had pre-existing local modifications and was left untouched.

## 4. Findings, ordered by severity

### P0: experiment validity and core method

**P0.1 Future target leakage in the shortcut.** `SyntheticShortcutInjector.inject_shortcut` builds the cue from the **future** label `y` when provided ([injector](../src/data_engine/shortcut_injector.py#L142)). All three training scripts and the [benchmark](../src/evaluation/benchmark_runner.py#L38) pass `y=by`, including at test time. This gives the model a transformed version of the answer in its input. OOD evaluation then inverts that answer-derived cue. Any observed degradation or recovery can be an artifact of privileged information unavailable at deployment. Redesign the intervention from past-observable information or a controlled data-generating process, with labels never supplied to an inference transform. Add a test proving `X_test` is identical when only future `Y_test` changes.

**P0.2 Claimed null-space repair is not implemented.** The [patcher](../src/stage3_causal_guard/nullspace_patcher.py#L12) computes an SVD in `d_e` space, takes element magnitudes of the first right singular vector, and changes diagonal entries of a `d_inv × d_inv` identity matrix. There is no measured map from `Z_e` to `Z_inv`, no orthonormal basis in the space being projected, no `I - UUᵀ`, and no decision-weight patch. The resulting matrix generally fails idempotence and does not guarantee `P Z_e = 0` (the dimensions even differ). [Stage 3](../src/stage3_causal_guard/causal_guardrail.py#L61) projects `z_pred_latent`, then decodes it; it never patches `W`. The [test](../tests/test_nullspace_repair.py#L18) checks shape/finite values but not its named idempotence property. Choose either a defensible latent-state intervention or an actual weight projection, derive the required cross-space coupling, and test annihilation, symmetry, idempotence, clean-signal loss, and OOD benefit. If the coupling cannot be identified, report a representation-level robustness method rather than “causal weight repair.”

**P0.3 Checkpoints and benchmarks are unusable together.** The current saved Stage 1 model differs structurally from [ActiveVIAE](../src/stage1_state_constructor/viae_module.py#L31). The [benchmark test](../tests/test_evaluation_pipeline.py#L18) catches this and skips, while the CLI benchmark would fail. The runner ignores its `config_path`, hardcodes dimensions/splits, evaluates at most 15 test batches, and has no experiment manifest or five-seed loop ([runner](../src/evaluation/benchmark_runner.py#L28)). Record model/config/data hashes with each checkpoint, retrain after the design is fixed, and make incompatible checkpoints a clear failure rather than a skipped validation.

**P0.4 Invariant factorization is assumed, not established.** [Stage 1 training](../scripts/train_stage1.py#L35) fits PICA on two halves of **clean** training observations, then uses the same clean PICA projection as the reconstruction target for shortcut-poisoned input. This is privileged paired-clean supervision in the synthetic experiment, even if no human labels are used. [CRIBLoss](../src/stage1_state_constructor/crib_loss.py#L21) accepts `domain_labels` but never uses them; `lambda_res` is unused. The two-channel VAE has no demonstrated independence, identifiability, or separation criterion. A low reconstruction loss cannot prove `Z_inv` is causal or `Z_e` contains only spurious features. Design observable diagnostics (shortcut decoding accuracy, target-signal retention, environment leakage, cross-environment stability) and compare to simpler supervised/unsupervised alternatives.

### P1: monitoring, evaluation, and usability

**P1.1 The “topological radar” is not a validated shift statistic.** Hutchinson's estimator can estimate a Jacobian trace, but the [guard's transition function](../src/stage3_causal_guard/causal_guardrail.py#L38) pads a single latent state with zeros and feeds it into the forecast **head**, rather than the learned Markov transition. The [radar](../src/stage2_forecaster/hutchinson_radar.py#L38) takes the absolute batch mean of estimated trace; trace is local expansion/contraction, not generally curvature, topology, shortcut failure, or OOD likelihood. This statistic needs an ablation against a fixed calibrated threshold and standard drift detectors. Do not call it a topology guarantee.

**P1.2 MC dropout and beta adaptation are overstated.** [Activation caching](../src/stage2_forecaster/activation_cache.py#L23) evaluates the backbone once; [MC passes](../src/stage2_forecaster/mc_dropout_engine.py#L19) randomize only the final head's dropout. This is a limited uncertainty proxy and may miss representation-level uncertainty. Calibration uses the 80th percentile of validation variance ([Stage 2](../scripts/train_stage2.py#L82)), which by construction flags roughly 20% of similar validation samples before radar adjustment; it is not evidence of 95% normal early exit. During repair, the raised beta recomputes only `Z_e`; the original `Z_inv` forecast remains unchanged ([guard](../src/stage3_causal_guard/causal_guardrail.py#L61)). Thus “instant bottleneck tightening cleans the forecast” is not what this path computes. Measure gate AUROC/AUPRC, false alarms, miss rate, calibration, and beta sensitivity. Compare against deterministic residual and ensemble baselines.

**P1.3 Probabilistic and physical metrics are not yet meaningful.** [BenchmarkRunner](../src/evaluation/benchmark_runner.py#L62) creates Gaussian samples around point forecasts using fixed invented variances for baselines and a **latent** variance scalar for the proposed model. This is not an observation-space predictive distribution, so the reported CRPS cannot substantiate calibrated uncertainty. ECE is implemented but not emitted by the benchmark. “Causal consistency rate” in [metrics](../src/evaluation/metrics.py#L86) is merely an arbitrary standardized amplitude/smoothness range; neither causal consistency nor physical validity has been established. Rename it, derive domain-specific physical constraints in original units if needed, and evaluate actual empirical coverage, interval width, CRPS, and ECE from valid forecast samples.

**P1.4 Baseline labels and fairness need correction.** The local [LatentTSF baseline](../src/baselines/latent_tsf.py#L1) uses a convolutional autoencoder and a single latent MSE, omitting the official prediction-plus-alignment objective. The local [IRM baseline](../src/baselines/irm_patchtst.py#L1) is IRMv1, **not FOIL or InvarNet**. The [training script](../scripts/train_baselines.py#L24) trains the baselines for 4–5 epochs but the proposed representation for 20 and forecaster for 15, without matched validation selection. Name local approximations honestly, add faithful official baselines where feasible, and match tuning/data/compute budgets and seeds.

**P1.5 Dashboard currently misrepresents results and may crash.** [Dashboard](../dashboard/app.py#L61) creates untrained random models, fabricates latent variances, and selects datasets without loading them. It references `res['max_variance']` and `res['annihilation_norm']`, fields absent from the [guard result](../src/stage3_causal_guard/causal_guardrail.py#L79). Its chart labels channel 0 as oil temperature although OT is the last channel. Audit strings claim a patched decision head and exact annihilation, neither produced by the code. Replace with real checkpoint-backed replay, actual metrics, and a clear synthetic-demo label until then.

**P1.6 Latency and complexity claims are unproven.** The documents vary between Gate 2 at 30 and 130 passes; code uses 30, dashboard 50. CPU tests allow 20/150 ms and do not measure end-to-end streaming or GPU synchronization. SVD and repeated encoding are included in repair latency; total latency is separate. A dense `d_inv × d_inv` projector and SVD are not simply `O(d)`, and the asserted `O(T×D)` causal-graph “explosion” is an informal size argument, not a demonstrated complexity comparison. Define device, batch size, warmup, synchronization, p50/p95/p99, memory, and what the 2 ms clock includes. Avoid “zero delay.”

### P2: specification and reproducibility

- [README](../README.md#L1), slide 11, and the draft report say objectives/phases are complete, while the empirical evidence is incomplete. Replace completion labels with “implemented prototype,” “validated,” or “pending” per deliverable.
- The report claims a PRISMA systematic review, but the visible materials do not include search dates, screening counts, exclusion reasons, or a traceable evidence table. Either produce these or describe it as a structured narrative review.
- Standard ETTh1 comparisons usually use fixed chronological 12/4/4 month borders; this repository uses proportional 60/20/20 borders. These are close but not identical and should not be presented as identical to published scores. Fix one protocol and state it exactly.
- The blueprint, framework, slides, report, and viva answers differ on dimensions, formulas, stage behavior, thresholds, supervisor title, and claimed measured results. Create one versioned specification and an evidence register. The figures “1.01→0.10,” “1.15 ms,” and “95% early exit” appear in presentation material, but no reproducible run, seed, dataset hash, hardware profile, or output artifact in this checkout establishes them.

## 5. Literature check and defensible research gap

| Work | What the primary source establishes | Implication for this FYP |
|---|---|---|
| [PatchTST](https://arxiv.org/abs/2211.14730) | Patch tokens and channel-independent forecasting. | Strong backbone/baseline; channel independence alone is not invariance. |
| [LatentTSF](https://proceedings.mlr.press/v306/yang26y.html), [official implementation](https://github.com/Muyiiiii/LatentTSF) | Latent forecasting with a pretrained, frozen AE and prediction/alignment losses. | The frozen representation is a reasonable robustness hypothesis to test, not proof that shortcuts are always “permanently locked.” Reproduce its actual objective. |
| [FOIL](https://arxiv.org/abs/2406.09130) | Infers environments without supplied environment labels and learns invariance with a surrogate target loss. | The gap **cannot** be “FOIL requires manual labels.” Compare against its environment inference and state the distinct test-time intervention question. |
| [InvarNet](https://github.com/Tamuzzy/InvarNet) | Uses geographic environments for smart-city forecasting. | Relevant example of explicit environment partitioning, not interchangeable with FOIL or IRMv1. |
| [PICA/VIAE](https://proceedings.iclr.cc/paper_files/paper/2026/hash/25458943db16e0f78f748ca5bc34fff6-Abstract-Conference.html) | Unsupervised invariant representation under a proposed SCM; PICA has linear/Gaussian assumptions. | Existing method supplies much of Stage 1; the FYP contribution must be in adaptation/integration/evaluation, and assumptions must be tested. |
| [CRIB](https://arxiv.org/abs/2509.23494), [Hyper-VIB](https://arxiv.org/abs/2511.15041) | CRIB targets missing-value forecasting; Hyper-VIB learns a hyperparameter-conditioned family for task-oriented communications. | Both inspire components; neither proves the combined time-series causal repair claims or a complete rate-distortion frontier here. |
| [MC dropout](https://proceedings.mlr.press/v48/gal16.html), [Hutchinson trace](https://pmc.ncbi.nlm.nih.gov/articles/PMC8553228/) | Approximate model uncertainty; stochastic Jacobian trace estimation. | Neither automatically yields calibrated OOD alarms or a topological safety detector. |
| [CARE](https://arxiv.org/abs/2204.09274), [causal repair survey](https://arxiv.org/abs/2504.17946), [OPLoRA](https://vision.ics.uci.edu/papers/oplora-orthogonal-projection-lora-prevents-catastrophic-forgetting-during-2026/) | CARE localizes and optimizes guilty neurons; the survey discusses repair challenges; OPLoRA protects LLM fine-tuning directions. | They motivate targeted intervention, but do not validate the proposed time-series projector or the slides' exact runtime/complexity comparison. |
| [Causal uncertainty / GACF](https://arxiv.org/abs/2603.17385) | Counterfactual generative flows and manifold tearing on scRNA-seq. | A different problem; its “topological radar” should not be treated as evidence that this forecast-head trace detects shortcut failure. |

**More precise gap statement:** Existing latent-state forecasting and invariant OOD forecasting provide representation-level solutions, while causal network repair examines targeted model changes. The testable opportunity is whether a *measured* shortcut subspace plus a calibrated trigger can improve shifted forecasting over strong baselines, at acceptable accuracy and latency cost. This is a proposed combination and empirical question; it is not yet a proved causal guarantee or a claim that all prior methods lack label-free learning.

## 6. Recommended study design

1. **Define the estimand and threat model.** State which variable is spuriously correlated with future OT, how it is observed at inference, which mechanisms shift, and whether clean source observations are available during training. Separate covariate shift, shortcut correlation reversal, and missingness. Use at least one negative control (no shortcut) and one failure case (shortcut aligned with genuine signal).
2. **Pre-register a small ETTh1 protocol.** Specify data version/hash, chronological borders, training-only scaling, lookback/horizon, channels, seeds, training budget, validation tuning, and held-out test usage. Generate synthetic scenarios using only information allowed at prediction time. Preserve both clean and corrupted labels for evaluation only.
3. **Establish simple reference points.** Seasonal naive, DLinear and ERM PatchTST; then faithful LatentTSF and FOIL or clearly named approximations. Compare the proposed method under equal data and tuning budgets. Report in-distribution and every OOD scenario, with uncertainty across seeds.
4. **Validate each scientific mechanism.** For Stage 1, measure temporal coherence, collapse, target retention, environment/shortcut leakage, and robustness. For Stage 2, evaluate detector AUROC/AUPRC, false alarms, lead time, calibration, and fixed-threshold ablation. For Stage 3, prove projection properties numerically and show OOD forecast gains without unacceptable ID degradation.
5. **Run ablations:** no PICA; frozen vs joint encoder; no Markov term; no consistency term; fixed beta vs hypernetwork; no radar; no repair; random projector; oracle shortcut direction. Keep the same run protocol for each.
6. **Report honest inference performance.** Show MSE/MAE, per-channel and OT error, actual CRPS/coverage if predictive samples are valid, detector quality, and synchronized p50/p95 latency for whole pipeline and repair portion. Include negative results and sensitivity to shortcut rank/strength.

## 7. Task breakdown and acceptance gates

| Order | Deliverable | Acceptance gate |
|---|---|---|
| 0 | Canonical mathematical and experimental specification | One consistent choice of latent-state or weight intervention, dimensions, beta behavior, Gate 2 pass budget, hypotheses, allowed input information, and metrics; slides/report synced later. |
| 1 | Data/shortcut redesign | No future-target input to injector; leakage regression test; documented train/validation/test borders; baseline shortcut visibly useful in training and broken at test. |
| 2 | Reproducible baseline harness | Fresh compatible checkpoints, configs/seeds/hashes, full held-out evaluation, honest method names; benchmark CI fails on mismatch. |
| 3 | Stage 1 validity | Demonstrated separation and retained predictive information across at least two training regimes; collapse/coherence diagnostics; every loss term either active or removed. |
| 4 | Stage 2 validity | Calibrated threshold on validation only; detection ROC/PR and alarm rates; head-only MC dropout and radar ablations; valid interval construction. |
| 5 | Stage 3 validity | Correctly derived and implemented operator, algebraic unit tests, clean/OOD effect, matched no-repair and oracle controls. If no identifiable subspace, revise the method claim. |
| 6 | ETTh1 study | Multiple seeds, complete ID/OOD tables and confidence intervals, statistical analysis appropriate for seed count, ablations and failure cases. |
| 7 | Generalization and performance | At least one further open dataset and distinct shift mechanism; device-specific end-to-end/repair latency distribution and peak memory. |
| 8 | UI, dissertation, and responsible-use artifacts | Dashboard loads real checkpoints/results and shows actual channel/interval/audit data; claims trace to run artifacts; method, limitations, ethics, and AI-use disclosure aligned. |

The first implementation cycle should tackle **tasks 0–2**. Those unblock trustworthy evidence and may change the best Stage 1–3 design. Defer the UI polish and safety-critical deployment language until real results exist.

## 8. Claim language for the current presentation

- Say **“prototype components implemented; empirical benchmark pending”**, not “all objectives complete.”
- Say **“synthetic shortcut intervention in latent space is under evaluation”**, not “causal weights are exactly zero” or “physically valid forecast guaranteed.”
- Say **“last-head dropout variance is an uncertainty proxy”**, not “calibrated 95% confidence” without coverage tests.
- Keep the 25% error, 80% detection, 2 ms repair, and 15–20% comparative gain as hypotheses/targets until recorded runs support them.
- Describe the clinical and geometry-aware flow applications as future work outside the current ETTh1 validation.

## 9. Review limitations

This is a source-code/document audit plus a local CPU unit run, not a completed reproduction. The repository has no raw ETTh1 CSV in `data/raw`, and the saved checkpoints cannot be loaded into the current Stage 1 architecture. Therefore no trustworthy comparative forecasting, OOD-detection, calibration, or GPU-latency number can be established from this checkout. The report deliberately does not infer unobserved model performance from the slides or old checkpoint filenames.
