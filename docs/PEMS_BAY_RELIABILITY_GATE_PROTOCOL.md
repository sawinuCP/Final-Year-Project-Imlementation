# Bounded reliability-gate experiment

This protocol is fixed before the CPU experiment. It builds on the [multi-fault audit](PEMS_BAY_MULTIFAULT_AUDIT_RESULT.md) and reuses the **saved** seed-42/43 `raw_full` and `neighbor_only` PEMS-BAY forecasters. No forecaster is retrained and no Colab run is needed. The target remains sensor `400069`; the final 20% chronological test period stays sealed. This is a limited development experiment, not the complete CausalTSF-Repair framework.

## Question

Can a small, **history-only reliability gate** keep the full model's normal accuracy while moving toward the neighbor-only model's error when the target observation becomes unreliable? The gate chooses between two complete forecasts. It does not edit model weights, prove a `Z_inv`/`Z_e` split, or claim causal identification.

## Fault-family transfer split

- **Gate-fit families:** normal, +0.5-standard-deviation offset, 0.5-standard-deviation Gaussian noise, and full target-history outage. These are generated from the **first half of early validation** only. Per-window training targets are the clipped difference between the saved full and neighbor forecasters' future MSE, `clip(MSE_full − MSE_neighbor, −1, +1)`. Future labels train the gate but are never inference features.
- **Threshold calibration:** use normal windows from the **second half of early validation**, starting after a 24-step gap. Set the routing threshold to `max(0, 95th percentile of predicted risk)`. No fault labels or later-validation scores choose the threshold.
- **Held-out fault families:** linear ramp, one-step spike, two-step lag, and partial six-step stuck. The full-window stuck fault is an additional **known easy diagnostic**, not a primary transfer score. The gate-fit offset, noise, and outage families are also reported on later validation as seen-family diagnostics.

The [audit protocol](PEMS_BAY_MULTIFAULT_AUDIT_PROTOCOL.md) fixes every fault operator and its magnitude. Random operators use its fixed seeds. Each approach sees identical windows and corruptions. The family split is disjoint **to the fitted gate**, but the research team has already viewed the later-validation scores for all families. Consequently this is *development* evidence; an independent test or setting remains necessary for a final claim.

## One fixed candidate and controls

Fit a `HistGradientBoostingRegressor` with `max_iter=100`, `learning_rate=0.05`, `max_leaf_nodes=15`, `l2_regularization=1`, and a fixed seed. Its inference features are observed target-history variation and slope, a train-fitted neighbor-to-target history residual, neighbor volatility, and disagreement between the two **saved** forecasts. It never sees the future target or fault identity at inference. A predicted risk above the calibrated threshold selects the neighbor forecast; otherwise use the full forecast.

Compare the gate with the saved full, saved neighbor-only, saved target-dropout, and the two previous simple gates. Report normal, every fault, held-out-family mean and worst standardized MSE and speed MAE, normal routing rate, and each fault's routing rate. No model or threshold selection uses later validation.

## Decision rule and limitation

Advance this gate as a **candidate for further research** only if both seeds meet all of these development conditions on later validation:

1. Normal MSE ≤ **1.10×** saved full-model normal MSE.
2. Held-out-family mean MSE ≤ **0.95×** the better of target-dropout and always-neighbor held-out means.
3. Held-out-family worst MSE ≤ **1.10×** the always-neighbor worst MSE.

Also report the exact values; passing these screens is not proof of a publishable causal contribution. If it fails, document which faults and features limit transfer and keep the stronger simple control. Do not add a second gate, adjust the fault magnitudes, or retune thresholds on the already-viewed later segment. The [SRAF-ID](https://www.mdpi.com/1424-8220/26/16/5263) and [SensorFault-Bench](https://github.com/awindmann/SensorFault-Bench) literature informs the need for strong repair baselines and disjoint fault-family evaluation, but this small target-specific experiment is not a reproduction of either.
