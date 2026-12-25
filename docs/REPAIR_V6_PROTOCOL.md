# CausalTSF-Repair v6: test rules

Written and committed on 25 December 2026, before version 6 is scored on any ETTh1 test month or on SensorFault-Bench.

## What kind of test this is

**This is a repeated test, not an unseen one.** ETTh1 is the main dataset. Its test and later months were already scored for versions 3 to 5, and version 5's weak points there are the reason version 6 exists. Version 6 itself was designed only on rows 0 to 11,520 (training and validation months). Its settings were not chosen on test scores, but the project's direction was.

The Beijing data kept aside for one unseen check is not used here.

## System

1. **Readers and finder of version 5**, unchanged.
2. **Three more kinds of forecast:** the trusted week alone, the target sensor alone (if it works), and the average of seven iTransformers that see the same readings. They are trained with random sensors hidden, as in [Exogenous Dropout](https://arxiv.org/abs/2607.05452), and never on simulated faults. One is trained on all windows, and six each leave out a different block of months.
3. **Measured errors.** On training months left out of the fit, we measure the errors that all forecasts make together, once with nothing broken and once for each broken sensor, for three ages of the trusted week.
4. **Risk weighting.** For each window, the weights are not negative, sum to one, and minimise the expected squared error. That error mixes the measured errors with the finder's probabilities. It also adds a penalty for forecasts that use a suspect sensor and have moved away from those that do not.

Two settings were chosen on the development months: "nothing is wrong" counts 10 times more than in the finder's training, and the penalty has weight 3. The design was chosen with seeds 1 and 2 and confirmed with seed 3, all on development months. In that check the plain average beat version 6 on broken links in one of the two periods, so rule 5 may fail.

The code is `src/repair_v6/`, the runner `scripts/run_repair_v6.py` and the scoring `scripts/summarise_repair_v6.py`, as in the commit that adds this file.

## Rivals, all scored on the same windows in the same run

- Version 5, and version 5 without repair.
- iTransformer with sensor hiding: the same seven networks that version 6 uses, on their own.
- iTransformer with fault training: seven networks of the same size, trained on data we damage.
- The plain average of version 5 and the sensor-hiding networks. If it wins, risk weighting adds nothing.
- The old reading and the last value.

DLinear, PatchTST and iTransformer from the version 5 benchmark are also shown for the two published benchmarks. Those come from separate runs with their own random faults.

## Tests

ETTh1, 96 hours in and 96 hours out, oil temperature only, seeds 1 to 5, trusted week 14, 45 and 90 days old.

1. **Our own task:** target sensor lost or noisy, test months and later months (four sets). Four kinds of broken link and six sensor faults.
2. **Standard ETTh1** with working sensors.
3. **SensorFault-Bench**, oil temperature version. Version 5's finder and the fault training rival practise on damage to one sensor at a time. Their noise, drift, stuck and spike damage is similar to some of the scored faults, so version 6 also gains from this through the finder.

## Pass rules

On each of the four sets of our own task:

1. **Broken links, against version 5:** at least 10% lower error.
2. **Broken links, against both iTransformers:** lower error than each.
3. **Broken links, against the old reading and the last value:** lower error than each.
4. **Sensor faults, against version 5:** at least 10% lower error.
5. **Broken links and sensor faults, against the plain average:** lower error on both.
6. **Normal data:** at most 2% higher error than no repair.

On the published benchmarks:

7. **Standard ETTh1:** at most 2% higher error than no repair.
8. **SensorFault-Bench, average over faults:** lower error than version 5 and than no repair.
9. **SensorFault-Bench, worst fault:** lower error than version 5.

Rules 1 to 5 also need a 95% interval above zero for each comparison. Intervals resample 16-day stretches of time.

**Overall claim.** We say version 6 "does" rules 1 to 6 only where at least three of the four sets pass. Every result is reported, pass or fail. The test is run once and the design is not changed afterwards.

## Known limits

- The broken links and faults are simulated. Only the sensor data is real.
- The trusted week is assumed to be correct.
- Version 6 trains seven networks, so it needs much more training time than version 5.
