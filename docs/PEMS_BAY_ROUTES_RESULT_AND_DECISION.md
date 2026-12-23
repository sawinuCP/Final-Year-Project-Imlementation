# PEMS-BAY forecast routes: full two-seed result and decision

This evaluates the [frozen route protocol](PEMS_BAY_ROUTE_PROTOCOL.md) on the selected [PEMS-BAY sensor-fault task](PEMS_BAY_FEASIBILITY.md). It is a development comparison on real traffic readings with an **artificial** target-sensor fault, not a result for the full CausalTSF-Repair guard.

## Provenance and audit

The supplied `causaltsf_pems_bay_routes_results.zip` has SHA-256 `f73b23bd71a5d28838fa969dd39262647c102560565b084dfaefc71cad62e0ba` and passed ZIP integrity checking. Its manifest records Git commit `87b3e395a841691d903fd61bd2caecaed49e4c3f` on `v2-impls`, a Tesla T4, seeds 42/43, 10 full epochs (`quick_smoke_only: false`), target `400069`, fault `stuck_at_first`, and `test_period_scored: false`. Both result JSONs verify against the bundled feasibility and fault-screen SHA-256 hashes. Each run used 36,458 train, 2,594 early-validation and 2,571 separated later-validation windows. The source CSV hash matches the fixed screen. Results ZIP and checkpoints are not committed; the scripts and protocol are reproducible from the branch.

Each route selected its own epoch using the equal-weight average of **normal and stuck-fault MSE on early validation**. All numbers below are **later validation**, target-standardized MSE (lower is better). The test period remains unopened.

| Route | Seed 42 normal | Seed 42 stuck | Seed 42 outage | Seed 43 normal | Seed 43 stuck | Seed 43 outage |
|---|---:|---:|---:|---:|---:|---:|
| Raw full MLP | **0.0839** | 0.2214 | 0.8737 | 0.0837 | 0.2145 | 1.0146 |
| Raw MLP + target dropout | 0.0952 | 0.1273 | **0.1063** | 0.1044 | 0.1320 | 0.1130 |
| Neighbor-only MLP | 0.1105 | **0.1105** | 0.1105 | 0.1084 | **0.1084** | **0.1084** |
| Two-branch fusion | 0.0850 | 0.2518 | 0.9042 | **0.0806** | 0.2608 | 0.8839 |
| Two-branch fusion + target dropout | 0.0880 | 0.1363 | 0.1087 | 0.0943 | 0.1419 | 0.1193 |

The fixed ridge controls were normal/full **0.1057**, stuck/full **0.2727**, neighbor-only **0.1653**, and raw-detector-gated stuck **0.1934**. The learned MLP controls outperform these ridge controls on their corresponding later-validation routes, but comparisons across model families have different parameter counts and training budgets. Within each MLP architecture, target dropout substantially improves robustness while modestly changing normal accuracy. The two-branch model has 12,076 parameters, the raw full/dropout model 19,916, and the neighbor-only model 18,380.

## Frozen decision rule

The proposed **two-branch target-dropout** route had to meet all three screens in **both** seeds:

| Screen | Seed 42 | Seed 43 | Result |
|---|---:|---:|---|
| Normal MSE ≤1.2× raw-full MSE | 1.049× | 1.127× | Pass |
| Stuck MSE ≤0.9× better of raw-dropout and neighbor-only MSE | 1.233× the better control | 1.309× the better control | **Fail** |
| Outage MSE ≤1.2× neighbor-only outage MSE | 0.983× | 1.100× | Pass |

The required stuck-fault MSE limits were **0.0995** and **0.0976**; the route scored **0.1363** and **0.1419**. The no-dropout two-branch route also failed badly under the stuck fault (0.2518/0.2608). **Decision: do not advance this two-branch route as the proposed repair method.** It does not beat the strongest simple control on the fixed fault in either seed. Reworking its architecture or thresholds after viewing these later-validation scores would require a new written development protocol and would not make this segment independent confirmation.

## What the result means and a simple replay control

The artificial stuck fault is applied independently to each forecast window. It does not simulate one field sensor failing continuously across many windows.

The task exposes a real trade-off: the best normal full-input forecasts are about **0.08–0.09** MSE, while the always-neighbor forecast is about **0.11** but is unaffected by target faults. Target-channel dropout narrows the gap and is a strong required baseline. The target/neighbor feature split alone does not supply a reliable intervention, and nothing here verifies an invariant/environmental latent separation.

The fault freezes **every target value in the 12-step history** to the first reading. That makes it visibly different from normal traffic without examining future targets. As an exploratory sanity check, `scripts/replay_pems_stuck_variance_gate.py` flags a window when its target-history variance is below the **early-normal validation 1st percentile** (`0.000329` in standardized units). On later validation this simple history-only score reached **1.000 AUROC**, flagged **100%** of the artificial faults, and flagged **0.39%** of normal windows. It is a direct detector for this specific construction, not a general sensor-failure detector. The earlier neighbor-disagreement detector had only 0.542 AUROC because it was poorly matched to a constant-window fault.

| Variance-gated replay | Seed 42 normal | Seed 42 stuck | Seed 43 normal | Seed 43 stuck |
|---|---:|---:|---:|---:|
| Full-input forecast if normal; neighbor-only forecast if flagged | **0.0838** | **0.1105** | **0.0834** | **0.1084** |

These CPU results replay the **saved full-input and neighbor-only checkpoints**; no new training or test data were used. The gated fault score equals always-neighbor because every injected stuck window was flagged. Normal error is effectively the full-input score. This control reaches the useful clean/fault trade-off without a latent projector. Because the detector idea was examined after seeing the route comparison, these are **development diagnostics**, not independent confirmation. The local output `runs/pems_bay_variance_gate.json` is ignored by Git. Reproduce with `python scripts/replay_pems_stuck_variance_gate.py --archive <path-to-causaltsf_pems_bay_routes_results.zip>` after recreating the fixed local screen files.

**Revised decision:** stop using this stuck fault as the primary evidence for a distinctive causal or latent repair method. A direct variance check almost solves it by construction. Do not spend another Colab run refining a projector on this fault. Keep the negative two-branch result and the simple detector/dropout/neighbor controls in the dissertation. Before another model experiment, define a fault and evaluation protocol where future-label-free simple controls do not already solve the problem, or narrow the FYP claim to a carefully measured robustness/failure analysis. The test period stays sealed until such a method and protocol are fixed.

Two relevant comparison points sharpen this decision. [SRAF-ID](https://www.mdpi.com/1424-8220/26/16/5263) already studies prediction-oriented temporal and graph-neighbor repair for faulty METR-LA and PEMS-BAY histories, so basic neighbor fusion cannot be claimed as a new traffic-forecasting contribution. [SensorFault-Bench](https://arxiv.org/abs/2605.10822) provides a public multi-fault protocol that separates clean error from worst-fault error and tests transfer to held-out fault families. Its [code](https://github.com/awindmann/SensorFault-Bench) is a candidate reference for a new, predeclared robustness evaluation. Adopting it would require checking that its datasets, target definition and baselines match this FYP question; its published results are not directly comparable with this single-target pilot.

Do not claim a general causal self-healing contribution, zero-delay repair, calibration, or transfer to unseen faults from this run. The research contribution remains open; the negative two-branch result and the strong dropout/neighbor controls are valid findings to retain in the dissertation.
