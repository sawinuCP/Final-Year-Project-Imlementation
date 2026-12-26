# Version 5 against LatentTSF on ETTh1: plan

Written on 27 December 2026, before any test month was scored with LatentTSF. Version 5 stays frozen and is trained again in each run with its own settings.

**This is a repeated test for version 5.** ETTh1 was used while versions 3 to 7 were designed, so version 5 may look slightly better than it would on new data. LatentTSF was tuned by its authors on standard ETTh1 too.

## Which LatentTSF

[Yang et al., ICML 2026](https://arxiv.org/abs/2602.00297). We **rebuilt** it from the paper and the [authors' MIT-licensed code](https://github.com/Muyiiiii/LatentTSF); we did not run their program or use their trained files. The rebuild (`src/latent_tsf/model.py`) uses their ETTh1 settings: the same autoencoder, frozen after training, 32 hidden channels, and their loss. The base forecasters are DLinear, PatchTST and iTransformer, three of the paper's six. The old frozen-encoder model in `src/baselines/latent_tsf.py` is not used.

## Check 1: is the rebuild faithful?

`scripts/check_latent_tsf.py`: 720 hours in, 96 out, all seven sensors, standard split, five seeds, compared with the paper's Table 7.

| | DLinear | PatchTST | iTransformer |
|---|---|---|---|
| Original (paper) | 0.375 | 0.372 | 0.397 |
| With LatentTSF (paper) | 0.366 | 0.370 | 0.392 |

**Rule:** we call the rebuild faithful for a base forecaster if our average error with LatentTSF is within 5% of the paper. If it is not, we say so next to every result that uses it.

The same runs also give the oil temperature error alone, which is the only part that can be compared with version 5.

## Check 2: the comparison

`scripts/compare_latent_tsf.py`, five seeds, 96 hours ahead, error on oil temperature only. Splits, windows and damage are those of the [earlier benchmark](REPAIR_V5_BENCHMARK_PLAN.md).

| Test | LatentTSF versions |
|---|---|
| Standard ETTh1 | as published with 96 hours of history, and with the paper's 720 hours from check 1 |
| SensorFault-Bench, oil temperature | as published, with 96 hours |
| Our own task: broken links and sensor faults, oil sensor lost or noisy, test and later months | with the trusted week, its levels and its age, like version 5 |

Every version in our program is trained with and without damaged training data. On SensorFault-Bench and standard ETTh1 there is also a version that sees the trusted week. Two training recipes are tried, the authors' and ours, and the one with the lower validation error is kept.

**Our additions, because the published model has no such inputs:** the trusted week is placed before the current window as extra history, all readings are taken as changes since that week, and one linear layer adds its levels and its age.

## Our other versions

- **Versions 6 and 7** are shown in the same tables, from their saved final test (`runs/v7_final`): same splits, windows, trusted week ages, damage types and five seeds. The random damage and noise were drawn separately, so small differences should not be read as real. Version 5 is in both sets of runs, which shows how large that effect is.
- **Versions 3 and 4 are not mixed in.** They did not use a trusted week, and version 4 was scored with other windows and seeds.
- Version 5 stays the final model whatever this comparison shows.

## Rules

1. For each test we compare version 5 with **the best LatentTSF version on that test**. Choosing it after scoring favours LatentTSF.
2. "Better" needs a lower average error and a 95% interval that excludes zero (16-day stretches on our own task, 8-day stretches elsewhere). Otherwise we say "no certain difference".
3. All results are reported, wins and losses. Version 5 has already lost to the plain forecasters on standard ETTh1, so we expect it to lose to LatentTSF there.

## What makes the comparison unfair

- LatentTSF was designed for normal forecasting, not for broken sensors. Our own task was designed for version 5.
- DLinear and PatchTST treat every hidden channel separately, so they cannot move information between channels when the oil sensor is lost. iTransformer can.
- The paper's numbers average all seven sensors. They cannot be put next to an oil temperature error.
