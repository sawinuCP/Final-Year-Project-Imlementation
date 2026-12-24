# CausalTSF-Repair v4: frozen final test protocol

Written and committed on 24 December 2026, before any v4 or v3 model was scored on the final data.

## System

1. **Ordinary forecaster.** Always runs. Trained on windows whose sensor levels (0.8 standard deviations) and sizes (15%) are varied at random, in the history and the future together.
2. **Stage 1, repair forecaster.** Trained the same way, with one random sensor hidden in two thirds of windows.
3. **Stage 2, finder.** Five small networks, averaged. Trained on normal data that we damage, one random sensor at a time. They give a probability to "nothing is wrong" and to each sensor. A warning is raised at a 5% false alarm limit set on validation data.
4. **Stage 3, repair.** Only when one sensor is at least 90% likely to be wrong, hide it and forecast again. Otherwise the ordinary forecast is kept.

## Final data, used once

- **Station 1, later period:** ETTh1 hourly rows 14,400 to 17,419. These come after the usual benchmark period. The models are trained on station 1.
- **Station 2, test period:** hourly readings (every fourth row) of ETTm2, rows 11,520 to 14,399. The models are trained again on station 2.

Station 2's later period stays unused for future work.

## Task

96 hours in, 96 hours out. HUFL carries a copy of oil temperature (OT), which breaks in the same four ways as in version 3. **Main case:** OT sensor lost. **Easier case:** OT sensor noisy but working (calibration error 0.3). Also scored: six ordinary sensor faults and three faults that no model or finder was trained on (delay, clipping, half size).

Seeds 42, 100, 2024, 7 and 999. Every second window. Main measure: OT mean squared error. Intervals resample 192-hour blocks.

## Pass rules, applied to each station separately

Main case:

1. On broken shortcuts, repair cuts error by at least 25% against version 4 without repair, and the 95% interval is above zero.
2. On broken shortcuts, repair beats version 4 fault training, and the 95% interval is above zero.
3. On normal data, error is at least 25% lower than version 3, and lower than the constant average.
4. On broken shortcuts, error is lower than the constant average.
5. The warning catches at least 80% of broken shortcuts on average, with at most 10% false alarms.
6. Repair adds at most 1% error on normal data and at most 10% on ordinary faults and on new faults.

Easier case:

7. On broken shortcuts, repair adds at most 10% error against no repair.

Speed:

8. The finder and the repair add less than 2 ms per window on one CPU core (median, nothing else running).

All rules are reported, pass or fail. The final test is run once, and the design is not changed afterwards.

## What development showed (ETTh1 test period, already used by version 3)

- Repair cut error on broken shortcuts by 33% in the main case, but the error (3.90) was still twice the constant average (1.97). Rule 4 will probably fail.
- The warning caught 65% of broken shortcuts in the main case. Rule 5 will probably fail, mainly because of the sign flip.
- Version 3 with repair was slightly better on broken shortcuts in the main case (3.63), and much worse elsewhere.
- Repair made ordinary faults 9% worse in the main case and broken shortcuts 8% worse in the easier case. Rules 6 and 7 are close.
- About ten designs were tried before this one, so development results are optimistic.

## Known limits

- The finder is trained on reversed and lost links, which are close to two of the four test breaks. The fault training baseline sees the same damage. The three new faults were not used in training.
- The shortcut and faults are simulated.
- Station 2's validation data is used once before the test, only to check that the software runs.
