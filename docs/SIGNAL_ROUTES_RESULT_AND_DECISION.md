# Signal-route results and research decision

This records the user-provided `causaltsf_signal_routes_results.zip` and the CPU checkpoint replays. It is **exploratory later-validation evidence**, not a final test or a general causal claim. The ZIP passes CRC validation. Both seeds used full 15-epoch runs on commit `7fa964b`, the same generated CSV SHA-256 `90c865fa3c47b1bbe42b7d20d49f4e79e8ffedac40c029682589f0ec2531e46e`, and 1,201 later-validation windows. Each saved no-PICA forecaster replay matched its earlier archived scores. No test split was opened.

## The predeclared screen failed

Lower OT MSE is better. The first number is seed 42 and the second is seed 43.

| Route | Normal ID | Inverted proxy | No cue | Interpretation |
|---|---:|---:|---:|---|
| Saved `Z_inv` only | 0.335 / 0.360 | 1.817 / 1.764 | 0.726 / 0.798 | Good normal forecast; shortcut-sensitive. |
| `Z_inv + Z_e`, direct decode | 1.494 / 1.473 | 0.832 / 0.843 | 1.046 / 1.144 | Large normal damage; fails both predeclared gates. |
| Same, 50% proxy dropout | 1.151 / 1.221 | 0.635 / 0.687 | 0.820 / 1.027 | Some inversion improvement, still severe normal damage and above the sensor-only fault score. |
| Raw proxy + sensors | 0.337 / 0.372 | 4.196 / 4.066 | 1.175 / 1.122 | Confirms a useful but brittle shortcut. |
| Raw proxy + sensors, 50% dropout | 0.468 / 0.539 | 0.568 / 0.654 | 0.493 / 0.536 | Simple training improves robustness with an ID trade-off. |
| Raw other sensors only | 0.542 / 0.502 | 0.542 / 0.502 | 0.542 / 0.502 | Strong and stable fallback. |

The predeclared latent-route screen required ID OT MSE ≤0.402/0.432 and inversion OT MSE ≤0.555/0.500. **Neither combined route passes either screen in either seed.** The raw dropout route also fails the ID threshold and is worse than the sensor-only route under inversion. This does not justify adding a live latent repair gate to the current representation. The raw and latent models have different parameter counts (172,832 versus 136,416), so compare their scores as practical controls, not as an isolated architectural ablation.

## Why the combined route failed

The result is more specific than “`Z_e` is useless.” The saved `Z_e` has target information in a mean-future probe, but the tested combination cannot use it correctly:

1. Stage 1 trains `dec_inv(Z_inv)` toward the **clean** history, while its full reconstruction `dec_inv(Z_inv) + dec_e(Z_e)` targets the **observed** history in which OT was masked and a proxy inserted. Thus `dec_e` is trained partly to undo clean-OT reconstruction. The combined route applies this observed-input correction to a **clean future OT target**, a different task.
2. `LatentPatchTST` handles each latent dimension independently with shared weights. Concatenating `Z_e` to its input forecasts those four dimensions separately; they cannot inform the `Z_inv` forecast in this architecture. The only path by which `Z_e` changes the output is the `dec_e` addition.
3. A CPU oracle check using the **true future** latents makes the mismatch direct: for the no-PICA representation, `dec_inv(Z_inv_future)` has OT reconstruction MSE **0.0328/0.0360**, whereas adding `dec_e(Z_e_future)` raises it to **1.304/1.345**. With the trained combined forecaster, dropping only the `Z_e` decoder contribution gives normal OT MSE **0.343/0.357**, versus **1.494/1.473** with it. Under inversion, the `Z_e` addition lowers error by cancelling another error, but the oracle result shows that is not reliable clean-target reconstruction.

The oracle check is now reproducible in `scripts/diagnose_redundant_information.py` as `oracle_decoder`. It uses future labels **only for diagnosis**, never for a deployable forecast. The previous claim that “combined latent” tested whether useful `Z_e` information improves `Z_inv` forecasting was too broad: it tested separate-channel forecasting plus a decoder addition, **not cross-channel fusion**.

## Simple detect-and-fallback control

I also replayed the saved raw proxy and other-sensor models with an input-only consistency detector. It correlates the observed proxy with the two known redundant sensor channels HULL and MUFL. Its threshold is the lower 1% quantile of **early ID validation only**; later ID and inversion windows are separated by a lookback+horizon gap. There is no future target in the detector.

| Later-validation metric | Seed 42 | Seed 43 |
|---|---:|---:|
| Inversion-vs-ID AUROC | 1.000 | 1.000 |
| ID flags | 7.9% | 7.9% |
| Inversion flags | 100% | 100% |
| Gated normal OT MSE | 0.370 | 0.368 |
| Gated inversion OT MSE | 0.542 | 0.502 |

This simple control beats the tested combined latent routes under inversion while preserving much better normal accuracy. Its later ID false-alarm rate is higher than its 1% early calibration rate, so drift still matters. It uses **known synthetic redundancy** and the same inversion family; it is not proof of general fault detection. It does show that this positive control is too easy to use as stand-alone evidence for a distinctive latent self-repair method.

The 15-epoch raw sensor-only control here is weaker than the earlier 5-epoch recoverability control (0.462/0.417 inverted-proxy MSE). The gate replay uses the actual saved 15-epoch model and does not substitute the better older score. Epoch selection would need an early validation segment and a new, fixed protocol; it cannot be chosen from the later scores above.

## Decision and next work

**Stop GPU model iteration on this synthetic inversion task for now.** It has served its purpose: it exposed information loss from PICA, a target/decoder mismatch, and a simple fallback that handles the known fault. Do not claim the full blueprint's causal disentanglement, automatic self-healing, weight patching, calibrated forecasts or latency target from these results.

The next work is on the code/research side, before the user needs another Colab run:

1. Specify an **independent sensor-fault task** with naturally redundant measurements and a fault whose detection is not already solved by an obvious input statistic. [METR-LA/DCRNN](https://github.com/liyaguang/DCRNN) provides a documented traffic-sensor network; [UCI Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality) has five co-located sensor responses and reference measurements but only 9,358 hourly records with `-200` missing markers. Treat both as candidates, not assumed valid tasks. Screen several targets with simple other-sensor and proxy-using forecasters using training/validation only. Fix horizon, split, missing-value handling, sensor selection and fault before looking at model results.
2. If an independent task passes recoverability and a nontrivial shortcut-failure gate, build a **true fusion** forecaster that lets `Z_e` affect predicted `Z_inv` while decoding the clean target through `dec_inv` only. Train its objective against clean future targets, compare it with the saved `Z_inv` route, raw dropout, sensor-only and raw-gated fallback, and apply a new predeclared validation screen. `Z_e` should be retained only if it adds fault-robust predictive information without normal damage.
3. Only if that comparison demonstrates a clear advantage should the monitor and latent intervention be evaluated, including false alarms, ID damage, unseen faults and synchronized GPU latency. Otherwise narrow the dissertation contribution to the measured representation/failure analysis and simple robust forecasting controls.

The full `v2-impls` research roadmap remains in [research decision plan](RESEARCH_DECISION_PLAN.md). The repeated synthetic results are valuable negative evidence, but another same-task Colab run is not the next scientific step.
