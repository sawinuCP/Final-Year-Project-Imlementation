# CausalTSF-Repair v4: final test result

Run once on 24 December 2026, after the rules in `REPAIR_V4_PROTOCOL.md` were committed (bf7363e). Five seeds. Full numbers: `docs/results/repair_v4_test_summary.json`.

- **Station 1:** ETTh1, later months that no model had been scored on.
- **Station 2:** ETTm2 at hourly steps, test months. Models were trained again on this station.

## Rules

| Rule | Station 1 | Station 2 |
|---|---|---|
| 1. Repair cuts error on broken shortcuts by at least 25% | Pass (33.1%, 95% interval 31.2 to 34.9) | Fail (21.8%, 18.5 to 25.1) |
| 2. Repair beats training on faults on broken shortcuts | Pass (5.3%, 3.1 to 6.8) | Fail (16.7% worse) |
| 3. Normal error at least 25% below version 3, and below the constant average | Pass (50.1%) | Pass (72.6%) |
| 4. Broken shortcuts: better than the constant average | Fail (1.74 against 0.99) | Fail (5.14 against 1.60) |
| 5. Warns on at least 80% of broken shortcuts, at most 10% false alarms | Fail (72%, 5.6% false) | Fail (36%, 3.8% false) |
| 6. Little harm on normal data and other faults | Pass (at most 1.7% worse) | Pass (at most 3.5% worse) |
| 7. Easier case: repair adds at most 10% error | Pass (8.4% worse) | Pass (2.4% worse) |
| 8. Adds less than 2 ms | Pass (1.84 ms) | Fail (2.08 ms) |
| **Total** | **6 of 8** | **3 of 8** |

Rule 2 on station 1 is not stable: repair was worse in two of the five seeds.
Rule 8 was timed after the test, on one core with nothing else of ours running. Both values are close to the limit.

## Oil temperature error, main case (oil sensor lost, MSE, lower is better)

| Method | Station 1 normal | Station 1 broken shortcuts | Station 2 normal | Station 2 broken shortcuts |
|---|---|---|---|---|
| Version 4 with repair | 0.394 | 1.743 | 0.695 | 5.140 |
| Version 4 without repair | 0.394 | 2.606 | 0.726 | 6.568 |
| Version 4 trained on faults | 0.453 | 1.842 | 0.865 | 4.403 |
| Version 4, always repair | 0.388 | 1.119 | 0.571 | 3.467 |
| Version 4, perfect finder | 0.394 | 1.055 | 0.726 | 3.689 |
| Version 3 with repair | 0.788 | 1.394 | 2.535 | 2.848 |
| Constant average | 0.995 | 0.995 | 1.597 | 1.597 |

## What this shows

1. **Repair helps when the finder is sure.** Flips with a new rhythm were repaired correctly in every station 1 window and 89% of station 2 windows. On station 1 this cut their error from about 2.75 to 1.06.
2. **Sign flips are still missed.** They were repaired correctly in 1% of station 1 windows and 8% of station 2 windows. They cause the largest remaining error.
3. **Even a perfect finder does not beat the constant average on broken shortcuts.** With the oil sensor lost and HUFL hidden, the other five sensors say too little about oil temperature. This is a limit of the task as well as of the finder.
4. **The finder did not carry over well to station 2.** Its warning rate there was half of station 1's. It also hid a sensor in 17% of normal station 2 windows, which the 3.8% false alarm figure does not count, because warnings and repairs use separate limits. This did not raise the normal error.
5. **Version 4 is much better than version 3 on normal data and ordinary faults, but worse on broken shortcuts.** It relies more on the shortcut, so it loses more when the shortcut breaks. The normal gain comes from forecaster training, not from repair.
6. **The 90% limit is cautious.** "Always repair" had lower error on broken shortcuts at both stations, but it more than doubled that error in the easier case on station 1 (0.18 to 0.43). It was not the chosen design, so it is not the result.

The breaks and faults are simulated. Station 2's later months are still unused.
