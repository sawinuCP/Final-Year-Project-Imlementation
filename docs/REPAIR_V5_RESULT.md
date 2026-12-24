# CausalTSF-Repair v5: final test result

Run once on 24 December 2026, after the design and the [rules](REPAIR_V5_PROTOCOL.md) were committed (`fc0b7e6`). The code was not changed in between. Five data sets, two cases, five seeds: 50 training runs.

## Answer

**55 of 60 checks passed, and every rule held on at least four of the five sets in both cases.** So all the claims planned in the protocol stand. On broken shortcuts with the target sensor lost, version 5 cut the error by 41% to 48% against no repair.

There are three important limits:

- **At transformer station 2, a very simple method was better when the target sensor was lost.** "Faded memory" (the old reading pulled towards the average) had lower error than version 5 on normal data, broken shortcuts and faults. The constant average was also better on normal data and faults. The intervals are wide, so the size of the gap is uncertain. No rule covered these two baselines.
- **The plausibility check did not help.** On broken shortcuts, version 5 without it was as good in Beijing and slightly better at station 2 (2% and 6%). It should not be presented as a contribution.
- **Version 5 uses one trusted week of older readings that version 4 did not have.** The two versions' errors are not comparable. The fair comparison is with the baselines below, which all get the same week.

## Rules

Cut in error, with 95% intervals. Positive means version 5 is better.

**Main case: target sensor lost**

| Rule | Changping | Gucheng | Nongzhanguan | Wanshouxigong | Station 2 | Passed |
|---|---|---|---|---|---|---|
| 1. Breaks, against no repair (at least 20%) | 41% [34, 48] | 48% [41, 53] | 43% [34, 50] | 44% [35, 50] | 41% [31, 48] | 5 of 5 |
| 2. Breaks, against old reading | 53% [49, 58] | 57% [52, 63] | 54% [49, 59] | 56% [51, 60] | 57% [49, 62] | 5 of 5 |
| 3. Breaks, against fault training | 11% [4, 17] | 16% [8, 24] | **4% [-1, 8] fail** | 10% [7, 13] | 36% [24, 43] | 4 of 5 |
| 4. Breaks, against plain averaging | 33% [26, 39] | 39% [32, 44] | 35% [27, 42] | 37% [28, 43] | 33% [22, 40] | 5 of 5 |
| 5. Normal, against no repair (at least -2%) | 1% | 1% | 1% | 0% | 5% | 5 of 5 |
| 6. Faults, against no repair (at least 0%) | 6% | 8% | 8% | 6% | 12% | 5 of 5 |

**Easier case: target sensor noisy**

| Rule | Changping | Gucheng | Nongzhanguan | Wanshouxigong | Station 2 | Passed |
|---|---|---|---|---|---|---|
| 1. Breaks, against no repair (at least 5%) | 6% [2, 10] | 8% [3, 12] | 10% [5, 15] | 8% [3, 13] | **1% [-6, 9] fail** | 4 of 5 |
| 2. Breaks, against old reading | 56% [50, 61] | 60% [54, 66] | 56% [50, 62] | 57% [52, 63] | 72% [67, 76] | 5 of 5 |
| 3. Breaks, against fault training | 14% [6, 20] | 13% [5, 19] | **4% [-1, 9] fail** | 9% [5, 14] | 50% [36, 59] | 4 of 5 |
| 4. Breaks, against plain averaging | 6% [1, 10] | 8% [3, 13] | 9% [4, 14] | 8% [3, 13] | **2% [-6, 11] fail** | 4 of 5 |
| 5. Normal, against no repair (at least -2%) | 0% | 1% | 0% | 0% | 1% | 5 of 5 |
| 6. Faults, against no repair (at least 0%) | 5% | 6% | 5% | 5% | **-0.5% [-3, 3] fail** | 4 of 5 |

At station 2 in the main case, rule 3 passed on average but only three of the five seeds were better than fault training.

## Errors on broken shortcuts, main case

Mean squared error, lower is better.

| Method | Changping | Gucheng | Nongzhanguan | Wanshouxigong | Station 2 |
|---|---|---|---|---|---|
| **Version 5** | **0.507** | **0.433** | **0.451** | **0.470** | 0.603 |
| Version 5 without the plausibility check | 0.505 | 0.433 | 0.451 | 0.470 | 0.593 |
| No repair | 0.865 | 0.830 | 0.789 | 0.833 | 1.031 |
| Average of all readers | 0.758 | 0.708 | 0.695 | 0.740 | 0.901 |
| Fault training | 0.569 | 0.514 | 0.468 | 0.521 | 0.939 |
| Old reading | 1.087 | 1.019 | 0.985 | 1.063 | 1.392 |
| Faded memory | 0.896 | 0.854 | 0.837 | 0.885 | **0.581** |
| Constant average | 1.048 | 1.009 | 0.966 | 1.030 | 0.626 |
| Perfect finder (reference) | 0.491 | 0.413 | 0.444 | 0.459 | 0.554 |

All other tables are in `results/repair_v5_test_summary.json` and on the dashboard.

## What works

- **Finding the broken shortcut.** In the main case, the top suspect was right in 90% to 93% of broken windows. Version 5 came within 2% to 9% of a perfect finder, so better finding has little left to give there.
- **Inversions are nearly solved.** Both inversion breaks were found almost every time.
- **No harm on normal data.** Error never rose against no repair.

## What does not work

- **Lost links are harder.** The top suspect was right in about 70% of windows, and in 48% in the easier case at station 2. There, repair made sign flips and lost links worse than no repair (0.470 against 0.393, and 0.440 against 0.367).
- **Slow faults are often missed.** For offset and drift the suspect was right in about 40% to 65% of windows.
- **The warning light is weak at station 2.** It came on in 1% of sign flips in the main case. Its limit is set on validation data and does not transfer. The repair does not depend on it.
- **Fault training is a strong baseline.** At Nongzhanguan in the main case it was better than version 5 on normal data (by 6%) and on faults (by 7%).
- **An old trusted week hurts at station 2.** On broken shortcuts in the main case, error rose from 0.34 with a 14-day-old week to 0.90 with a 90-day-old one, worse than the constant average (0.63).

## Limits

- The shortcut, breaks and faults are simulated. Only the sensor readings are real.
- The finder is trained on damage similar to some of the test breaks. Fault training sees the same damage.
- The four Beijing stations share one city and its weather, so they are not four independent tests.
- Station 2's final period is only 126 days, and its earlier periods were used to design version 5.
- The trusted week is assumed to be correct.
- The six Beijing stations never used, and the last year of Tiantan and Huairou, stay unused for future work.

## Repeat it

```
python scripts/run_repair_v5.py station2 lost 1 later --final --out runs/v5_final
python scripts/summarise_repair_v5.py "runs/v5_final/*.json" docs/results/repair_v5_test_summary.json
python scripts/save_repair_v5_demo.py station1 station2 Nongzhanguan
streamlit run dashboard/repair_v5_app.py
```

The first line is one of the 50 runs. The Beijing data is UCI dataset 501 (CC BY 4.0), unpacked in `data/raw/beijing/`.
