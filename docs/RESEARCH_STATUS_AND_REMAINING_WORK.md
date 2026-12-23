# Research status and remaining work

Updated after the two-seed redundant-sensor Colab study and saved-checkpoint information audit. This page distinguishes working software from demonstrated research results. The detailed numbers and changes are in [V2 implementation log](V2_IMPLEMENTATION_LOG.md); the evidence-based next experiments and stop rules are in [research decision plan](RESEARCH_DECISION_PLAN.md).

## Where we are

The repository has a runnable research **prototype**: an input-only synthetic shortcut, trainable VIAE/latent forecaster, monitor, latent projector, Colab notebook, checks, and result archives. I ran the full matched study on Colab T4 with seeds 42 and 43 and replayed its saved checkpoints locally. This is beyond a component-only demo, but it is **before** a validated final method.

The strongest repeatable observation is that the consistency term is needed for good OT forecasting under the current training budget: removing it makes the model much worse in both seeds. PICA helps normal OT forecasting in both seeds, but its shift benefit is inconsistent and it hurts all-channel ID accuracy. These are useful ablations, not proof that the latent split identifies causal variables.

The current repair claim is **not supported**. The inversion-trained projector can improve the inversion it was fitted for, but a simple raw detector and cue-zero fallback do better. The projector damages normal forecasts and fails to transfer to the newly screened gain, offset and lag faults. The current MC-based monitor also failed on the circular shift. None of these experiments demonstrates general OOD detection, safe causal repair, calibrated probabilistic forecasts, or the latency targets in the slides.

The independent ETTm2 **data feasibility** pilot is complete. Losing target history made simple forecasts much worse, but the remaining channels alone were weaker than a constant forecast for both OT and an exploratory HUFL target at the 96-step horizon. ETTm2 therefore failed the pre-set recoverability gate for this outage task. No CausalTSF-Repair model was trained or validated on ETTm2, and its test split remains untouched.

A deterministic synthetic **positive control** passes that feasibility gate: a target-sensor outage hurts proxy-reliant forecasts while independent noisy sensors retain enough information to predict the target. The full two-seed GPU representation experiment is now complete. The other-sensors-only control scored 0.462/0.417 OT MSE under proxy inversion (seeds 42/43), but the proposed PICA representation scored 1.784/1.674 and was also poor in normal conditions (1.212/1.233). The matched no-PICA representation had much better normal accuracy (0.335/0.360). The saved PICA direction contains much of the shared target/sensor variation, so the next step is representation diagnosis and repair before a live monitor/projector comparison. Synthetic success would test a mechanism, not establish real-world generalization.

A CPU audit of those checkpoints found that a fixed linear probe on `Z_e` predicts mean future OT better than the same probe on `Z_inv` in both seeds (0.385/0.400 versus 0.500/0.510 later-validation MSE). This is evidence that useful signal reaches `Z_e`; it is not a full-horizon or causal result. The next experiment now has written candidate routes, simple baselines, acceptance thresholds and stopping rules before another GPU run.

The saved-checkpoint full-horizon comparison is now implemented and CPU smoke checked. Its one-cell Colab notebook accepts the prior full results ZIP, reuses both no-PICA representations, and trains combined-latent, proxy-dropout and raw sensor controls without repeating Stage 1. The next full GPU results are **pending**; quick smoke numbers must not be used as evidence. See [research decision plan](RESEARCH_DECISION_PLAN.md) for the predeclared screen.

## What remains, in order

| Milestone | Concrete deliverable | Current state |
|---|---|---|
| 1. Valid research task | A written sensor-failure protocol with a useful training shortcut, a meaningful failure at deployment, and enough target information left to recover; fixed before evaluation | **Met for the synthetic positive control.** Full two-seed proxy-using controls fail under inversion while other-sensor controls remain accurate. Real ETTh1/ETTm2 outage tasks still fail the recoverability screen. |
| 2. Reproducible comparison | Same splits, inputs, training/tuning budget and several seeds for proposed model, no repair, raw detector/fallback, simple forecast baselines, and justified literature baselines | **Partial.** Two matched representation seeds and some local controls exist; faithful FOIL/LatentTSF and an independent dataset do not. |
| 3. Mechanism evidence | Test what information is in `Z_inv` and `Z_e`, whether shortcut information leaks, and whether a detected fault can be removed without deleting target signal | **Blocked by representation loss on the positive control.** PICA's removed direction is strongly correlated with OT and redundant sensors; candidate representations must preserve that signal before testing a repair gate. Causal identification and safe cross-fault repair are unproved. |
| 4. Full evaluation | Independent holdout/dataset, MSE and MAE on target and all channels, detection AUROC/false alarms, ID damage, ablations, uncertainty over seeds, and synchronized GPU latency | **Open.** Current numbers are exploratory ETTh1 validation; no final confirmatory test or substantiated 2 ms claim. |
| 5. Dissertation and presentation | Align equations, method, tables, negative results and limitations with what code actually does; make claims match evidence | **Open.** The original blueprint still describes weight patching and stronger causal/latency guarantees than the v2 implementation demonstrates. |

## Decision rule for the final contribution

If a predeclared, recoverable fault produces substantial failure and the proposed monitor plus intervention improves it over **both** no repair and simple controls across seeds and an independent setting, the self-repair contribution can be argued with measured limits. If this does not happen, report the narrower findings honestly: which representation constraints help on which task, where PICA removes predictive information, and when latent projection fails. The earlier ETTh1 consistency/PICA benefits do not transfer automatically to this redundant-sensor control. That analysis can still be valid research, but it is different from the original self-healing claim.

No project-completion percentage is meaningful yet: most engineering pieces exist, while the key scientific success criterion remains open. Do not use ETTh1 test data to choose the next fault or method.
