# How often must the trusted week be refreshed? Result

26 December 2026. Version 5, frozen, five seeds, ETTh1. The [plan](REFRESH_STUDY_PLAN.md) was committed before the runs. All 10 runs finished. One technical fix was made after the plan: the first trial stopped because the finder's warning limit had not been set, which does not affect the forecast. Every number, with intervals, is in [refresh_study_summary.json](results/refresh_study_summary.json).

This describes version 5. It is not an unseen test, because these months were scored before.

## Answer

**Refresh the trusted week about every two weeks.** This was the longest interval that kept the average error on broken links within 1.5 times its weekly-refresh level in all four sets.

**With a week this fresh, version 5 has no clear advantage over simply repeating the old reading when a link breaks.** Its advantage is on normal data. See "The important limit" below.

## Longest safe interval, broken links

Days between refreshes, by how much extra error is accepted compared with refreshing every 7 days. We fixed 1.5 in advance.

| Oil sensor | Months | At most 1.25 times | **At most 1.5 times** | At most 2 times |
|---|---|---|---|---|
| Lost | test | 14 | **14** | 21 |
| Lost | later | 45 | **83** (longest tested) | 83 |
| Noisy | test | 21 | **30** | 45 |
| Noisy | later | 83 | **83** (longest tested) | 83 |

The strictest set decides the answer. There, 21 days was only just over the limit (1.51 times, interval 1.23 to 1.95), and 14 days gave 1.20 times (1.04 to 1.40). So "two to three weeks" is as exact as this study can be.

## Error by age of the trusted week

Version 5, mean squared error.

| Oil sensor | Months | Data | 7 days | 14 | 30 | 45 | 60 | 90 |
|---|---|---|---|---|---|---|---|---|
| Lost | test | normal | 0.060 | 0.059 | 0.067 | 0.070 | 0.080 | 0.112 |
| Lost | test | broken link | 0.132 | 0.170 | 0.434 | 0.803 | 1.259 | 2.065 |
| Lost | later | normal | 0.091 | 0.095 | 0.095 | 0.095 | 0.094 | 0.097 |
| Lost | later | broken link | 0.109 | 0.129 | 0.147 | 0.147 | 0.156 | 0.317 |
| Noisy | test | normal | 0.060 | 0.059 | 0.064 | 0.065 | 0.068 | 0.094 |
| Noisy | test | broken link | 0.110 | 0.115 | 0.170 | 0.251 | 0.382 | 0.617 |
| Noisy | later | normal | 0.095 | 0.096 | 0.097 | 0.097 | 0.097 | 0.098 |
| Noisy | later | broken link | 0.139 | 0.155 | 0.162 | 0.168 | 0.176 | 0.215 |

- **While nothing is broken, the age hardly matters** up to about 45 days.
- **When a link breaks, it matters a lot in the test months** and much less in the later months. We did not study why.
- **Without repair, a broken link gives an error of 2.8 to 6.0 at every age.** Version 5 cuts this by 83% to 98% at every refresh interval.

## The important limit

Average error with a refresh every 14 days:

| Oil sensor | Months | Normal: version 5 | Normal: old reading | Broken link: version 5 | Broken link: old reading |
|---|---|---|---|---|---|
| Lost | test | 0.060 | 0.102 | 0.180 | 0.102 |
| Lost | later | 0.094 | 0.135 | 0.122 | 0.135 |
| Noisy | test | 0.060 | 0.102 | 0.118 | 0.102 |
| Noisy | later | 0.096 | 0.135 | 0.150 | 0.135 |

The old reading ignores all current sensors, so a broken link cannot hurt it. With a lost oil sensor in the test months it beats version 5 on broken links at every interval. In the other three sets, the difference on broken links is not certain.

Version 5 is much better on normal data, by 29% to 41% here. So it is the better choice when links are usually healthy and break only sometimes. If broken links were the usual state, the old reading would be simpler and as good or better.

## Limits

- One transformer and about two years of data. The breaks and faults are simulated.
- The trusted week is assumed to be correct, and it is at least 7 days old in this design.
- The four sets share the same two periods, so they are not four independent tests.
