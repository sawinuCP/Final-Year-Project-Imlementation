# CausalTSF-Repair v7: test rules

Written and committed on 26 December 2026, before version 7 is scored on any ETTh1 test month, on SensorFault-Bench or on any reserved Beijing data.

## What kind of test this is

**On ETTh1 this is a repeated test, not an unseen one.** Its test and later months were already scored for versions 3 to 6. We also looked at version 6's errors in the test months to explain why it failed, so the idea behind version 7 was partly learned from them. Every setting of version 7 was chosen on rows 0 to 11,520 only (training and validation months).

**On Beijing air quality it is an unseen test.** The last year of two stations, Tiantan and Huairou (rows 26,304 to 35,064), has never been scored by any version. It is a small extra check. ETTh1 stays the main dataset. The other six stations stay reserved.

## System

Version 7 keeps version 5's readers and finder and version 6's risk weighting. It changes three things:

1. **The networks correct a safe forecast.** They start from the trusted week alone if the target sensor is lost, and from the target sensor alone otherwise. They see neither absolute levels nor the age of the trusted week.
2. **Errors are measured more honestly.** For each block of months, every training window that shares an hour with the block is removed, including through its trusted week.
3. **A step towards the plain average.** The forecast moves towards the average of version 5 and the networks by half of the probability that something is broken.

"Nothing is wrong" still counts 10 times more than in the finder's training, and the disagreement penalty still has weight 3.

## How the design was chosen

Four checks each hid one season from training: autumn 2016, winter, spring, and late summer 2017. Each was run with the target sensor lost, noisy, and unchanged. Six ways of combining and 16 settings were compared with seed 1. Two candidates were then compared with seeds 2 and 3, using a rule written before those results existed.

Error divided by version 5's error, geometric mean over the seasons and cases, seeds 2 and 3:

| Version | Normal | Broken links | Sensor faults | All | Worst single check |
|---|---|---|---|---|---|
| 6 | 1.020 | 0.919 | 0.916 | 0.950 | 1.84 |
| 7 without the third change | 0.963 | 0.933 | 0.919 | 0.938 | 1.15 |
| **7** | **0.963** | **0.893** | **0.925** | **0.927** | **1.16** |

**Expected weak point:** spring. There version 7 was up to 16% worse than version 5. In winter, version 6 was often better than version 7.

The code is `src/repair_v7/`, the runner `scripts/run_repair_v7.py` and the scoring `scripts/summarise_repair_v7.py`, as in the commit that adds this file.

## Rivals, all scored on the same windows in the same run

- Version 5, version 6, and version 5 without repair.
- Version 7's networks on their own, and the plain average of version 5 and these networks.
- iTransformer with sensor hiding (version 6's networks) and iTransformer with fault training, seven networks each. The second is left out on Beijing to save time.
- The old reading and the last value.

## Tests

96 hours in and 96 hours out, trusted week 14, 45 and 90 days old.

1. **Our own task on ETTh1:** target sensor lost or noisy, test months and later months (four sets), four kinds of broken link and six sensor faults. Seeds 1 to 5.
2. **Standard ETTh1**, oil temperature from working sensors. Seeds 1 to 5.
3. **SensorFault-Bench**, oil temperature version. Seeds 1 to 5.
4. **Our own task on the reserved Beijing year:** two stations, target sensor lost or noisy (four sets). Seeds 1 and 2.

## Pass rules

**Main rules, on ETTh1.** The overall error is the geometric mean, over the four sets and three kinds of data (normal, broken link, sensor fault), of version 7's error divided by the rival's.

1. **Against version 5:** overall below 1, with the whole 95% interval below 1.
2. **Against version 6:** the same.
3. **Safety:** in none of the 12 combinations more than 10% worse than version 5.

**Other rules on ETTh1.** Rules 4 to 7 need at least three of the four sets.

4. **Broken links:** below version 5 and below both iTransformers.
5. **Sensor faults:** below version 5 and below both iTransformers.
6. **Broken links:** below the old reading and the last value.
7. **Normal data:** at most 2% above no repair.
8. **The mix is worth it:** overall below the plain average, with the whole 95% interval below 1.

**Published benchmarks.**

9. **Standard ETTh1:** at most 2% above no repair.
10. **SensorFault-Bench, average over faults:** below version 5, version 6 and no repair.

**Unseen check.**

11. **Beijing:** overall below 1 against version 5 and against version 6.

Rules 4 to 6 also need a 95% interval above zero for each comparison. Intervals resample 16-day stretches of time.

**Overall claim.** We call version 7 "better than versions 5 and 6" only if rules 1, 2 and 11 pass, and "safe to replace version 5" only if rule 3 passes too. Every result is reported, pass or fail. The test is run once and the design is not changed afterwards.

## Known limits

- The broken links and faults are simulated. Only the sensor data is real.
- The trusted week is assumed to be correct.
- The season checks cover a single year of ETTh1, so each season was seen only once.
- Version 7 trains seven networks, so it needs much more training time than version 5.
