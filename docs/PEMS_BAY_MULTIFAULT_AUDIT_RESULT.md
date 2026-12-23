# PEMS-BAY multi-fault saved-model audit and research decision

The [fixed protocol](PEMS_BAY_MULTIFAULT_AUDIT_PROTOCOL.md) was written before this CPU replay. The input was the full two-seed `causaltsf_pems_bay_routes_results.zip` archive (SHA-256 `f73b23bd71a5d28838fa969dd39262647c102560565b084dfaefc71cad62e0ba`). The script `scripts/audit_pems_bay_multifault.py` loaded the saved full, target-dropout and neighbor-only models, verified source identity, and used the same **2,571 later-validation windows** for each case. No checkpoint was retrained and the final 20% test period was not scored. Local machine-readable results are in ignored `runs/pems_bay_multifault_audit.json`.

These are **development** results. The target and time segment were already used in earlier studies; the new fixed fault suite prevents within-audit case selection but cannot turn this segment into independent confirmation. Faults act on the target's 12 observed history points only. Future labels and neighbors are unchanged. The magnitudes are documented in the protocol and are not claims about field-fault prevalence.

## Per-fault target-standardized MSE

| Case | Full 42 / 43 | Target dropout 42 / 43 | Neighbor-only 42 / 43 | Variance gate 42 / 43 | Neighbor-disagreement gate 42 / 43 |
|---|---:|---:|---:|---:|---:|
| Normal | 0.084 / 0.084 | 0.095 / 0.104 | 0.111 / 0.108 | 0.084 / 0.083 | 0.084 / 0.084 |
| +0.5 SD offset | 0.249 / 0.311 | 0.106 / 0.111 | 0.111 / 0.108 | 0.247 / 0.308 | 0.259 / 0.313 |
| 0→+0.5 SD ramp | 0.181 / 0.213 | 0.109 / 0.122 | 0.111 / 0.108 | 0.181 / 0.213 | 0.185 / 0.214 |
| 0.5 SD Gaussian noise | 0.134 / 0.145 | 0.109 / 0.119 | 0.111 / 0.108 | 0.134 / 0.145 | 0.134 / 0.143 |
| One +3 SD spike | 0.193 / 0.213 | 0.133 / 0.148 | 0.111 / 0.108 | 0.193 / 0.213 | 0.188 / 0.191 |
| Two-step lag | 0.101 / 0.099 | 0.101 / 0.108 | 0.111 / 0.108 | 0.101 / 0.099 | 0.099 / 0.097 |
| Last six steps stuck | 0.142 / 0.141 | 0.111 / 0.117 | 0.111 / 0.108 | 0.144 / 0.145 | 0.126 / 0.125 |
| Full target outage | 0.874 / 1.015 | 0.106 / 0.113 | 0.111 / 0.108 | 0.111 / 0.108 | 0.209 / 0.231 |
| Full history stuck | 0.221 / 0.215 | 0.127 / 0.132 | 0.111 / 0.108 | 0.111 / 0.108 | 0.150 / 0.146 |

Across the eight non-normal cases, mean fault MSE was **0.262/0.294** for full input, **0.113/0.121** for target dropout, **0.111/0.108** for neighbor only, **0.153/0.167** for the variance gate, and **0.169/0.182** for the neighbor-disagreement gate. Worst-case MSE was **0.874/1.015**, **0.133/0.148**, **0.111/0.108**, **0.247/0.308**, and **0.259/0.313** in the same order. The mean is an **equal-weight stress summary**, not an estimate of real-world expected error, because fault frequencies are unknown.

The full model's normal error is lowest, but the offset, ramp, noise, spike and partial-stuck cases raise its error by about **1.6× to 3.7×** across seeds; outage is far worse. The two simple gates remain near full-model error on several of those faults: the variance gate flags only **0.4%** of offset windows and **0%** of ramp/noise/spike windows, while the neighbor-disagreement gate flags **1.9%** of offset, **0.9%** of ramp, **3.9%** of noise and **14.4%** of spike windows. On normal later validation, their flag rates are **0.39%** and **1.63%** respectively. The known full-stuck control is easy, but broader value faults leave a genuine **normal-accuracy versus fault-robustness trade-off** for this target.

## Decision and next method boundary

This audit supports a **research question**, not a new method result: can a forecast system keep near-full normal accuracy while approaching the neighbor-only fault floor **across an entire predeclared fault suite**, including fault families absent from training? The existing two-branch route and both simple gates fail that standard. Target-channel dropout and always-neighbor forecasting are strong baselines. The result does **not** establish that a causal latent projector is the best way to solve the trade-off.

Do not select the offset, spike or another single favorable case and start tuning the original projector. Before another GPU run, define one candidate reliability-aware method, a disjoint training-fault versus evaluation-fault split, and matched strong controls. Use clean error, mean and worst-fault error, false routing on normal inputs, two seeds at minimum, and a truly independent test only once the design is frozen. A candidate must beat both target dropout and always-neighbor on the agreed clean/fault trade-off; otherwise retain the negative finding. The current later-validation period is spent for design and cannot be used as confirmatory evidence.

Novelty needs care. [SRAF-ID](https://www.mdpi.com/1424-8220/26/16/5263) already combines temporal and graph-neighbor repair for METR-LA and PEMS-BAY. [SensorFault-Bench](https://github.com/awindmann/SensorFault-Bench) reports clean and worst-fault error and uses disjoint fault families to test transfer. This local audit borrows those evaluation principles but neither reproduces their full datasets nor beats their published methods. The original claims of orthogonal weight repair, causal disentanglement, calibrated output and millisecond zero-delay inference remain unverified.
