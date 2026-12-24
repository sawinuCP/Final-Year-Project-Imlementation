# Version 5 against existing benchmarks on ETTh1: plan

Written on 24 December 2026, before running it. Version 5 stays exactly as frozen in `repair-v5`. It is trained again for each task, with the same settings.

**This is not an unseen test.** All of ETTh1 was already used while versions 3 to 5 were designed, so version 5 may look slightly better than it would on new data. The unseen test is in [REPAIR_V5_RESULT.md](REPAIR_V5_RESULT.md).

## Three comparisons

| | 1. Standard forecasting | 2. SensorFault-Bench, oil temperature version | 3. Our own task |
|---|---|---|---|
| Sensors | working | eight published faults, up to four sensors at once, sometimes the oil sensor itself | broken shortcut or one faulty sensor, oil sensor lost or noisy |
| Split | standard ETTh1 | the benchmark's 60/20/20 | as in version 5 |
| Published numbers | PatchTST and DLinear papers, oil temperature table | SensorFault-Bench paper, Table 6 | none exist |
| Can we compare with the published numbers? | Yes, with the notes below | Yes, with the notes below | No. Only with models we train |

Every task: 96 hours ahead, oil temperature only, mean squared error in training standard deviations, five seeds.

## Methods

- **Version 5**, and its own forecast with no repair.
- **DLinear, PatchTST, iTransformer**, written again from their papers. "Published" versions see only the current 96 hours. "Informed" versions also get the trusted week, like version 5. Both are trained with and without damaged training data. The learning rate and stopping point are chosen on the validation period.
- **Old reading, last value and last day repeated.**

## What makes a comparison unfair

- **Version 5 uses an extra trusted week** that is 14, 45 or 90 days old. The published models do not. The informed models remove this difference.
- **Published models often use a longer history** (336 or 512 hours against our 96).
- **The common multivariate ETTh1 numbers** (for example 0.386 for iTransformer) average the error of all seven sensors. They cannot be compared with an oil temperature error.
- **SensorFault-Bench samples 10,000 test windows** with one seed and tunes up to 40 settings. We use every test window, one random fault per window, trusted week age and seed, and two learning rates.
- **Our models are our own versions.** We first check that they come close to the published numbers.

## What we expect

Version 5 averages the current window, because it was designed for broken sensors. It will probably lose to simple forecasters when every sensor works. All results are reported, wins and losses.
