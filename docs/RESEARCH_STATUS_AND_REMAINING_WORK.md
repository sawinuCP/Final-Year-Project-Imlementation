# Research status and remaining work

Updated after the two-seed representation study, fixed sensor-fault screen, and independent ETTm2 feasibility pilot. This page distinguishes working software from demonstrated research results. The detailed numbers and changes are in [V2 implementation log](V2_IMPLEMENTATION_LOG.md).

## Where we are

The repository has a runnable research **prototype**: an input-only synthetic shortcut, trainable VIAE/latent forecaster, monitor, latent projector, Colab notebook, checks, and result archives. I ran the full matched study on Colab T4 with seeds 42 and 43 and replayed its saved checkpoints locally. This is beyond a component-only demo, but it is **before** a validated final method.

The strongest repeatable observation is that the consistency term is needed for good OT forecasting under the current training budget: removing it makes the model much worse in both seeds. PICA helps normal OT forecasting in both seeds, but its shift benefit is inconsistent and it hurts all-channel ID accuracy. These are useful ablations, not proof that the latent split identifies causal variables.

The current repair claim is **not supported**. The inversion-trained projector can improve the inversion it was fitted for, but a simple raw detector and cue-zero fallback do better. The projector damages normal forecasts and fails to transfer to the newly screened gain, offset and lag faults. The current MC-based monitor also failed on the circular shift. None of these experiments demonstrates general OOD detection, safe causal repair, calibrated probabilistic forecasts, or the latency targets in the slides.

The independent ETTm2 **data feasibility** pilot is complete. Losing target history made simple forecasts much worse, but the remaining channels alone were weaker than a constant forecast for both OT and an exploratory HUFL target at the 96-step horizon. ETTm2 therefore failed the pre-set recoverability gate for this outage task. No CausalTSF-Repair model was trained or validated on ETTm2, and its test split remains untouched.

A deterministic synthetic **positive control** now passes that feasibility gate: a target-sensor outage hurts a normal ridge forecast while independent noisy sensors retain enough information to predict the target. The generator, data configuration, matched experiment runner, and one-cell Colab notebook are ready. Only a local quick wiring check has run; the full two-seed GPU experiment and live repair comparison are still open. Synthetic success would test a mechanism, not establish real-world generalization.

## What remains, in order

| Milestone | Concrete deliverable | Current state |
|---|---|---|
| 1. Valid research task | A written sensor-failure protocol with a useful training shortcut, a meaningful failure at deployment, and enough target information left to recover; fixed before evaluation | **Partial.** The controlled synthetic positive control is recoverable and damaging under ridge. Real ETTh1/ETTm2 outage tasks still fail the recoverability screen. |
| 2. Reproducible comparison | Same splits, inputs, training/tuning budget and several seeds for proposed model, no repair, raw detector/fallback, simple forecast baselines, and justified literature baselines | **Partial.** Two matched representation seeds and some local controls exist; faithful FOIL/LatentTSF and an independent dataset do not. |
| 3. Mechanism evidence | Test what information is in `Z_inv` and `Z_e`, whether shortcut information leaks, and whether a detected fault can be removed without deleting target signal | **Partial.** Latent scale and route probes exist; causal identification and safe cross-fault repair are unproved. |
| 4. Full evaluation | Independent holdout/dataset, MSE and MAE on target and all channels, detection AUROC/false alarms, ID damage, ablations, uncertainty over seeds, and synchronized GPU latency | **Open.** Current numbers are exploratory ETTh1 validation; no final confirmatory test or substantiated 2 ms claim. |
| 5. Dissertation and presentation | Align equations, method, tables, negative results and limitations with what code actually does; make claims match evidence | **Open.** The original blueprint still describes weight patching and stronger causal/latency guarantees than the v2 implementation demonstrates. |

## Decision rule for the final contribution

If a predeclared, recoverable fault produces substantial failure and the proposed monitor plus intervention improves it over **both** no repair and simple controls across seeds and an independent setting, the self-repair contribution can be argued with measured limits. If this does not happen, use the narrower result supported so far: an actively trained latent representation with a replicated consistency ablation and a target-specific PICA benefit, plus a careful analysis of when latent projection fails. That can still be valid research if the question, baselines, and negative results are presented honestly, but it is different from the original self-healing claim.

No project-completion percentage is meaningful yet: most engineering pieces exist, while the key scientific success criterion remains open. Do not use ETTh1 test data to choose the next fault or method.
