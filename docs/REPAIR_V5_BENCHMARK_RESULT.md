# Version 5 against existing benchmarks on ETTh1: result

24 December 2026. All 20 planned runs finished (four tasks, five seeds). Version 5 was not changed. The plan was written first: [REPAIR_V5_BENCHMARK_PLAN.md](REPAIR_V5_BENCHMARK_PLAN.md). Every number is in [repair_v5_benchmark_summary.json](results/repair_v5_benchmark_summary.json).

## Answer

- **Existing benchmarks: about level, not better.** Version 5 does not beat the established forecasters on standard ETTh1 or on SensorFault-Bench.
- **The problem this project targets: clearly better than most trained models, but not all.** Version 5 beats all of them when the oil sensor is lost and a shortcut breaks. When the oil sensor is only noisy, iTransformer is better on broken shortcuts.
- **This is not an unseen test.** ETTh1 was used while version 5 was designed. The unseen test is in [REPAIR_V5_RESULT.md](REPAIR_V5_RESULT.md).

All errors are mean squared error for oil temperature, 96 hours ahead. Lower is better. Ranges in brackets are 95% intervals.

## 1. Standard ETTh1, all sensors working

| Method | Our runs | Published |
|---|---|---|
| **Version 5** | **0.061** | |
| Version 5 without repair | 0.055 | |
| PatchTST | 0.056 | 0.055 to 0.059 |
| iTransformer | 0.057 | not found for oil temperature only |
| DLinear | 0.068 | 0.056 |
| Last value | 0.069 | |

Version 5 has 10% more error than its own forecast without repair [2, 22]. Its gap to PatchTST is not certain [1% better to 22% worse]. Our DLinear is weaker than the published one, which uses a longer history, so version 5 should not be said to beat DLinear here.

## 2. SensorFault-Bench, oil temperature version

| Method | No fault | Average of 8 faults | Worst fault |
|---|---|---|---|
| **Version 5** | **0.103** | **0.134** | **0.183** |
| Version 5 without repair | 0.102 | 0.125 | 0.189 |
| DLinear | 0.100 | 0.127 | 0.189 |
| PatchTST | 0.103 | 0.131 | 0.189 |
| iTransformer | 0.101 | 0.132 | 0.188 |
| DLinear, trusted week and fault training | 0.133 | 0.149 | 0.171 |
| iTransformer, trusted week and fault training | 0.130 | 0.145 | 0.175 |
| PatchTST, trusted week and fault training | 0.144 | 0.153 | 0.180 |

Published worst-fault errors (Table 6 of the paper, arXiv 2605.10822v2): TSMixer 0.182, DLinear 0.188, ModernTCN 0.188, PatchTST 0.195, GRU 0.200, Chronos-2 0.200, SeasonalNaive 0.261. We test every window with our own random faults, so these are a guide and not a ranking.

**The repair step hurts here.** It adds 31% error under noise [10, 70] and 35% under spikes [14, 78]. It helps slightly under attenuation (3.5%) and drift (1.7%). Version 5 was designed for one broken sensor, while this benchmark damages up to four at once.

## 3. Our own task

The trained models also get the trusted week. Each cell gives the better of the versions trained with and without faults.

| Case | Period | Version 5 | No repair | DLinear | PatchTST | iTransformer | Old reading |
|---|---|---|---|---|---|---|---|
| Lost, broken shortcut | test | 1.013 | 5.845 | 3.774 | 1.624 | 1.215 | **0.418** |
| Lost, broken shortcut | later | **0.198** | 2.842 | 1.449 | 0.526 | 0.369 | 0.261 |
| Lost, sensor fault | test | **0.309** | 0.506 | 0.405 | 0.361 | 1.088 | 0.418 |
| Lost, sensor fault | later | 0.238 | 0.592 | 0.303 | **0.222** | 0.332 | 0.261 |
| Noisy, broken shortcut | test | 0.327 | 5.764 | 2.124 | 0.656 | **0.217** | 0.418 |
| Noisy, broken shortcut | later | 0.179 | 2.803 | 0.890 | 0.246 | **0.156** | 0.261 |
| Noisy, sensor fault | test | **0.165** | 0.448 | 0.240 | 0.217 | 0.288 | 0.418 |
| Noisy, sensor fault | later | **0.156** | 0.521 | 0.247 | 0.175 | 0.172 | 0.261 |

With no damage, version 5 beats every one of these trained models in both cases and both periods.

**Where version 5 loses:**

- **Noisy oil sensor, broken shortcut.** iTransformer has the lower error in both periods. In the test period even repeating the last noisy value (0.245) beats version 5.
- **Lost oil sensor, broken shortcut, test period.** The old trusted reading alone (0.418) has less than half of version 5's error. In the later period version 5 is ahead, but not with certainty.
- **Lost oil sensor, sensor fault, later period.** PatchTST with fault training is 7% better, which is not certain.

## What can be claimed

- **Supported:** without repair, a broken shortcut makes the error very large, and version 5 cuts it by 83% to 94%. It keeps about the same error when nothing is broken in this task. It does this without the loss on working sensors that fault training caused.
- **Not supported:** that version 5 is the best forecaster, the best method on SensorFault-Bench, or always better than simple baselines.

The broken shortcuts are simulated, and our task has no published numbers from other projects.
