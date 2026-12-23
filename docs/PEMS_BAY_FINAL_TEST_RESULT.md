# PEMS-BAY final time-holdout result

The [protocol and runner](PEMS_BAY_FINAL_TEST_PROTOCOL.md) were committed and pushed as `4f3e4247d5d0adf6a3d39fa994c35a0f27ec6c59` **before** this one-time test. A `--verify-only` preflight reproduced source identity, case lists and all gate thresholds without test scoring. The final script then ran once and refused overwrite. No model, fault, seed or threshold was changed in response to the result.

## Provenance and coverage

- Machine-readable [complete result JSON](results/pems_bay_final_test.json), SHA-256 `6e1e27a2ee4470aa122455bef281cd63a9a38cf9edfe3316a2bad7322d4a4517`; it includes **every seed, case and route's MSE, raw speed MAE, window count and gate flag rate**.
- Evaluation code commit: `4f3e4247d5d0adf6a3d39fa994c35a0f27ec6c59`; saved seed-42/43 checkpoint commit: `87b3e395a841691d903fd61bd2caecaed49e4c3f`.
- Source PEMS-BAY CSV SHA-256: `c39dc8f5f3a7f1e9e9deeab1f3fdfa7b87d2b4e45b4075d4c3bd3c62c3051ef2`; checkpoint ZIP SHA-256: `f73b23bd71a5d28838fa969dd39262647c102560565b084dfaefc71cad62e0ba`.
- Test forecast starts at raw row **41,692**. All **10,413** possible 12-step-future windows had observed target labels; **0** were excluded. The preceding 12 timestamps from validation are permitted as historical input for the first test forecast. Scalers and gate calibration used train/early-validation data only.
- CPU replay environment: Python 3.11.9, NumPy 2.2.6, pandas 3.0.5, scikit-learn 1.6.1, PyTorch 2.6.0+cpu. The neural weights came from the earlier Tesla T4 training run. The test replay did not train a forecaster.

## Primary result

Target-standardized MSE, lower is better. **Mean and worst** are over the eight fixed non-normal faults with equal case weight; they do not estimate real fault frequency.

| Route | Seed 42 clean | Seed 42 mean fault | Seed 42 worst fault | Seed 43 clean | Seed 43 mean fault | Seed 43 worst fault |
|---|---:|---:|---:|---:|---:|---:|
| Raw full | 0.0745 | 0.2302 | 0.8073 | **0.0673** | 0.2575 | 0.9479 |
| Target dropout | 0.0783 | 0.0899 | 0.1099 | 0.0782 | 0.0924 | 0.1181 |
| Neighbor only | 0.0840 | **0.0840** | **0.0840** | 0.0775 | **0.0775** | **0.0775** |
| Two branch | **0.0725** | 0.2658 | 0.8130 | 0.0716 | 0.2803 | 0.7791 |
| Two branch + dropout | 0.0745 | 0.1189 | 0.1801 | 0.0775 | 0.1415 | 0.2270 |
| Variance gate | 0.0746 | 0.1271 | 0.2138 | 0.0675 | 0.1373 | 0.2771 |
| Neighbor-disagreement gate | 0.0769 | 0.1404 | 0.2155 | 0.0702 | 0.1521 | 0.2740 |
| Learned risk gate | 0.0785 | 0.0963 | 0.1316 | 0.0718 | 0.0928 | 0.1460 |

The full-input route retains the lowest or nearly lowest clean error, but has large fault-time degradation. Always-neighbor has the lowest equal-weight mean and worst fault error in **both seeds**. Target dropout gives a useful intermediate clean/fault trade-off but does not beat always-neighbor on the fault summary. The two-branch route's favorable clean score in seed 42 does **not** reverse its failed development decision: its fault-time error is much worse. The learned gate is better than the heuristic gates on the all-fault mean, yet remains worse than always-neighbor and target dropout on the fixed fault summary. These are route comparisons for this task, not a ranking of general traffic forecasting methods.

## Every fixed case, standardized MSE

Raw speed MAE and exact unrounded values are in the [result JSON](results/pems_bay_final_test.json). Each table cell uses the same 10,413 target windows.

### Seed 42

| Case | Full | Dropout | Neighbor | Two branch | Two branch + dropout | Variance gate | Disagreement gate | Risk gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal | 0.0745 | 0.0783 | 0.0840 | 0.0725 | 0.0745 | 0.0746 | 0.0769 | 0.0785 |
| Offset | 0.2149 | 0.0859 | 0.0840 | 0.2211 | 0.1801 | 0.2138 | 0.2155 | 0.0864 |
| Ramp | 0.1483 | 0.0867 | 0.0840 | 0.2442 | 0.1377 | 0.1483 | 0.1514 | 0.1193 |
| Noise | 0.1164 | 0.0889 | 0.0840 | 0.1646 | 0.1105 | 0.1164 | 0.1197 | 0.0849 |
| Spike | 0.1619 | 0.1099 | 0.0840 | 0.2577 | 0.1583 | 0.1619 | 0.1573 | 0.1316 |
| Lag | 0.0876 | 0.0808 | 0.0840 | 0.0837 | 0.0790 | 0.0875 | 0.0892 | 0.0842 |
| Partial stuck | 0.1218 | 0.0870 | 0.0840 | 0.1281 | 0.0918 | 0.1207 | 0.1057 | 0.0907 |
| Full outage | 0.8073 | 0.0832 | 0.0840 | 0.8130 | 0.0825 | 0.0840 | 0.1659 | 0.0864 |
| Full stuck | 0.1833 | 0.0970 | 0.0840 | 0.2141 | 0.1113 | 0.0840 | 0.1185 | 0.0874 |

### Seed 43

| Case | Full | Dropout | Neighbor | Two branch | Two branch + dropout | Variance gate | Disagreement gate | Risk gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal | 0.0673 | 0.0782 | 0.0775 | 0.0716 | 0.0775 | 0.0675 | 0.0702 | 0.0718 |
| Offset | 0.2783 | 0.0909 | 0.0775 | 0.2595 | 0.2270 | 0.2771 | 0.2740 | 0.0827 |
| Ramp | 0.1831 | 0.1025 | 0.0775 | 0.2721 | 0.1843 | 0.1831 | 0.1867 | 0.1035 |
| Noise | 0.1190 | 0.0909 | 0.0775 | 0.1839 | 0.1296 | 0.1190 | 0.1231 | 0.0862 |
| Spike | 0.1738 | 0.1181 | 0.0775 | 0.3096 | 0.2094 | 0.1738 | 0.1630 | 0.1460 |
| Lag | 0.0788 | 0.0799 | 0.0775 | 0.0845 | 0.0811 | 0.0789 | 0.0812 | 0.0740 |
| Partial stuck | 0.1111 | 0.0847 | 0.0775 | 0.1340 | 0.0961 | 0.1115 | 0.0961 | 0.0785 |
| Full outage | 0.9479 | 0.0799 | 0.0775 | 0.7791 | 0.0865 | 0.0775 | 0.1852 | 0.0880 |
| Full stuck | 0.1683 | 0.0927 | 0.0775 | 0.2197 | 0.1182 | 0.0775 | 0.1075 | 0.0836 |

## Gate behavior and held-out-fault transfer

| Case | Variance flag rate | Disagreement flag rate | Risk flag rate seed 42 | Risk flag rate seed 43 |
|---|---:|---:|---:|---:|
| Normal | 0.8% | 0.4% | 6.8% | 7.0% |
| Offset | 0.8% | 1.5% | 94.2% | 95.2% |
| Ramp | 0.0% | 0.4% | 39.1% | 78.0% |
| Noise | 0.0% | 0.6% | 52.2% | 29.8% |
| Spike | 0.0% | 9.0% | 11.1% | 9.1% |
| Lag | 1.8% | 0.4% | 9.2% | 9.2% |
| Partial stuck | 13.3% | 1.7% | 12.0% | 11.6% |
| Full outage | 100.0% | 17.0% | 98.6% | 81.2% |
| Full stuck | 100.0% | 4.8% | 48.5% | 14.4% |

On the four fault families excluded from risk-gate fitting (ramp, spike, lag and partial stuck), mean MSE was **0.1064/0.1005** for the risk gate, **0.0911/0.0963** for target dropout, and **0.0840/0.0775** for always-neighbor. Risk-gate worst held-out MSE was **0.1316/0.1460**, compared with neighbor-only **0.0840/0.0775**. The learned gate therefore still fails its predeclared transfer goal on the final time holdout. The spike is the clearest miss, with only 11.1%/9.1% of affected windows routed away from the full model.

## Interpretation and limits

The time holdout **confirms the development decision**, within this selected sensor task: simple target dropout and neighbor-only forecasting are strong; the original two-branch and learned-gate candidates do not beat them on the fixed fault suite. The full model keeps a clean-accuracy advantage but can fail badly when target history is unavailable or distorted. No post-test model selection was made.

This result is a **one-target, two-seed, artificial-window-fault time transfer**. The target was selected during validation, and its neighbor set and fault suite are specific to this study. It does not generalize to all PEMS-BAY sensors, natural device failures, other datasets, or the full causal self-healing blueprint. Equal-weight fault means do not reflect deployment prevalence; only target accuracy was scored. Causal disentanglement, orthogonal weight repair, calibrated uncertainty and the claimed latency remain unverified future work. The [final FYP scope](FYP_FINAL_SCOPE_DRAFT.md) should present this as a reproducible empirical robustness and failure analysis, not a successful novel repair method.
