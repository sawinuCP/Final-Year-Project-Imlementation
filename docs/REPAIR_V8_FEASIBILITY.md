# Is a version 8 worth building?

26 December 2026. Research note only. Nothing new was built or trained. The numbers come from the finished version 7 test on ETTh1 (five seeds). No Beijing score was opened.

## Answer

**No, not another version that combines the same forecasts in a new way.** Versions 6 and 7 both tried that and neither beat version 5. The room left is small.

**A larger gain needs new information**, above all a fresher trusted week. That can be measured with version 5 itself.

## How much room is left

Overall error on our own task, as a share of version 5's (geometric mean over 12 test situations). Version 7's official result is 1.023.

| Way of choosing between versions 5 and 7 | Error against version 5 | Worst situation |
|---|---|---|
| Version 7 only when the trusted week is 14 days old | 0.98 | 1.01 |
| Version 7 only when the oil sensor is noisy, not lost | 0.95 | 1.08 |
| Best of the two for every situation and age, picked with the answers known | 0.91 | 1.00 |

These rules were made **after** seeing the test scores, so they are ideas and not results. Even the last row, which no real system could reach by choosing this way, gains 9%.

## What matters more: the age of the trusted week

Version 5's error on broken links, test months:

| Oil sensor | 14 days old | 45 days old | 90 days old |
|---|---|---|---|
| Lost | 0.167 | 0.774 | 2.003 |
| Noisy | 0.115 | 0.244 | 0.629 |

With a lost oil sensor and a broken link, only the load sensors and the old week are left. They say little about today's oil temperature. We think this is missing information more than a weak model, but we have not proved it.

## Ideas from the literature

We read abstracts, plus parts of the Chronos-2 papers, not every full text.

| Idea | Evidence | Verdict |
|---|---|---|
| **Refresh the trusted week more often** | Our table above. Field studies of cheap sensors also find that an old calibration stops holding ([NO2 network](https://pubs.rsc.org/en/content/articlelanding/2023/ea/d2ea00145d), search summary only) | **Best option.** It is a new experiment with version 5, not a new model |
| **Use all readings since the trusted week**, not only the last 96 hours | It could show when a link broke. We found no paper that tests this for a failed sensor | Possible, unproven |
| **Pretrained forecasting model**, such as [Chronos-2](https://arxiv.org/abs/2510.15821) or [TS-ICL v2](https://arxiv.org/abs/2612.13610) | Strong general results. TS-ICL v2 reports robustness to missing readings and useless inputs. [Chronos-2 got worse as its inputs got noisier](https://arxiv.org/abs/2610.07232) | Possible, but ETT is one of Chronos-2's published test sets, and [overlap between training and test data](https://arxiv.org/abs/2510.13654) is a known problem. We could not confirm that ETTh1 is clean |
| **Keep updating the model during use** | A [strict audit](https://arxiv.org/abs/2610.12232) found gains of at most 0.5% on four of five datasets, and harm on ETTh2 with longer delays | Not worth it |
| **Choose sensors from the readings themselves** | [Environment-adaptive covariate selection](https://arxiv.org/abs/2601.02322) | Version 5 already works in this spirit |

## How a version 8 could be tested fairly

1. Design and choose only on ETTh1 rows 0 to 11,520, with each season hidden in turn.
2. Set a limit first: stop if it is not at least 5% better than version 5 there, or if any season is more than 10% worse. Version 7 showed 7% better, but with a worst case of 16% worse, and then failed.
3. Freeze it, then score ETTh1 once and call it a **repeated** test, because these months were already used for versions 3 to 7.
4. Use Beijing stations for the unseen test. Six stations have never been scored by any version. They share one city and its weather, so they are not six independent tests.

## The Beijing run of version 7

It compares versions 5, 6 and 7 on the last year of Tiantan and Huairou. It cannot change the choice of main version, because version 7 already failed its main rule on ETTh1. If the run is stopped and its files stay unopened, those two years can still serve as unseen data. The other six stations are untouched either way.
