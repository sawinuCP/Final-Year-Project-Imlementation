# CausalTSF-Repair v3: frozen ETTh1 test protocol

Written and committed before any v3 model was scored on the ETTh1 test period.

## System

An ordinary forecaster is trained as usual and never changed. The repair wraps around it.

1. **Stage 1, state encoder.** Trained on normal windows with one random sensor hidden. An information bottleneck and a consistency loss make the hidden view agree with the full view. It never sees a fault or a broken shortcut.
2. **Stage 2, monitor.** Learns how normal sensors move together. It raises an alarm when they disagree, with the limit set for 5% false alarms on validation data.
3. **Stage 3, repair.** Names the sensor whose removal best restores agreement, hides it, and forecasts again from the state encoder. Windows without an alarm keep the ordinary forecast.

## Task

ETTh1, 96 hours in and 96 hours out, standard split. The oil-temperature (OT) sensor is lost, and HUFL also carries a proxy of OT. Models can learn that shortcut. At test time the proxy breaks in four ways: sign flip, inversion with a new rhythm, delayed inversion, and total loss. Six ordinary sensor faults on a random working sensor are also scored. Only past inputs are changed.

A second, easier setting keeps a noisy OT sensor (calibration error 0.3). It checks whether repair still helps when the shortcut does little damage.

## Fixed choices

- Seeds 42, 100, 2024, 7 and 999. Twelve epochs, training stride 2, every second test window.
- Model selection uses the first quarter of validation. Alarm limits and intervals use the rest, after a 192-hour gap.
- Comparisons: no repair, random suspect, perfect finder, state model alone, no consistency loss, training on faults, sensor dropout, frozen encoder, and the training mean.

## Pass rules

Main measure: OT mean squared error averaged over the four shortcut breaks and five seeds. Intervals resample 192-hour blocks.

1. Repair cuts error by at least 25% against no repair, with an interval above zero.
2. The cut is positive in both halves of the test period.
3. At least 80% of broken windows are detected on average, with at most 10% false alarms.
4. Normal error rises by at most 5%.
5. CRPS and ECE both improve on average.
6. Repair adds under 2 ms per window (CPU, median).
7. Repair beats training on faults, with an interval above zero.

All rules are reported, pass or fail. The test is run once.

## What was tried on validation data first

This design is the fifth round, so validation results are optimistic.

1. With a noisy OT sensor, forecasters barely used the shortcut and repair had little to fix.
2. A larger OT calibration error gave the same picture.
3. With the OT sensor lost, the shortcut did real damage, but a single model that did both jobs repaired little.
4. Adding training on faults to that single model made repair redundant.
5. Keeping the ordinary forecaster separate worked best. On two seeds it cut error by about 29% on shortcut breaks. The monitor's block size was also chosen on validation data.

## Known limits

- The shortcut and faults are simulated. Two of the four breaks add a new rhythm that makes them easy to detect.
- Rule 3 may fail because total proxy loss was almost never detected on validation data.
- Hiding HUFL makes the forecast of HUFL itself worse, so all-sensor error is reported beside OT error.
