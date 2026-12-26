# CausalTSF-Repair v7: final test result

26 December 2026. All 20 planned ETTh1 runs finished without errors (four tasks, five seeds). The design and rules were committed first (`cdde4ca`, [REPAIR_V7_PROTOCOL.md](REPAIR_V7_PROTOCOL.md)) and the version 7 code was not changed afterwards. Every number is in [repair_v7_summary.json](results/repair_v7_summary.json).

## Answer

- **Version 7 is not better than version 5.** Its overall error is 1.02 times version 5's [0.98, 1.06], and in two of the 12 situations it is about 70% worse.
- **Version 7 is better than version 6**, with 15% less error overall.
- **Version 5 stays the final model.** The planned claims "better than versions 5 and 6" and "safe to replace version 5" both fail.

This was a repeated test on ETTh1, not an unseen one. All errors are mean squared error for oil temperature, 96 hours ahead. Lower is better. Brackets are 95% intervals.

## Rules

| Rule | Result | Verdict |
|---|---|---|
| 1. Overall below version 5, whole interval below 1 | 1.02 [0.98, 1.06] | **Fail** |
| 2. Overall below version 6, whole interval below 1 | 0.85 [0.78, 0.92] | **Pass** |
| 3. Never more than 10% worse than version 5 | 2 of 12 situations are, by 70% and 68% | **Fail** |
| 4. Broken links, below version 5 and both iTransformers | 2 of 4 sets (both noisy) | **Fail** |
| 5. Sensor faults, below version 5 and both iTransformers | 2 of 4 sets (both later months) | **Fail** |
| 6. Broken links, below old reading and last value | 1 of 4 sets | **Fail** |
| 7. Normal data, at most 2% above no repair | 3 of 4 sets | **Pass** |
| 8. Overall below the plain average, whole interval below 1 | 0.83 [0.79, 0.86] | **Pass** |
| 9. Standard ETTh1, at most 2% above no repair | 13% above | **Fail** |
| 10. SensorFault-Bench, average fault below versions 5, 6 and no repair | 0.1221 against 0.1348, 0.1222 and 0.1249 | **Pass**, but only just against version 6 |
| 11. Beijing | Stopped, not scored (see below) | **Not tested** |

Four of the ten scored rules pass.

## Our own task

| Oil sensor | Months | Data | Version 7 | Version 6 | Version 5 | No repair | Version 7 against version 5 |
|---|---|---|---|---|---|---|---|
| Lost | test | normal | 0.127 | 0.194 | **0.074** | 0.079 | 70% worse [32, 106] |
| Lost | test | broken link | 0.988 | **0.913** | 0.981 | 5.845 | 1% worse [-3, 6] |
| Lost | test | sensor fault | 0.357 | 0.372 | **0.325** | 0.506 | 10% worse [-2, 19] |
| Lost | later | normal | 0.098 | 0.100 | **0.096** | 0.097 | 2% worse [-2, 8] |
| Lost | later | broken link | 0.320 | 0.227 | **0.190** | 2.842 | 68% worse [48, 92] |
| Lost | later | sensor fault | 0.200 | **0.164** | 0.255 | 0.585 | 22% better [15, 28] |
| Noisy | test | normal | 0.076 | 0.156 | **0.070** | 0.079 | 8% worse [-7, 20] |
| Noisy | test | broken link | **0.261** | 0.457 | 0.329 | 5.765 | 21% better [10, 28] |
| Noisy | test | sensor fault | **0.169** | 0.274 | **0.169** | 0.436 | level [9% worse, 12% better] |
| Noisy | later | normal | **0.097** | 0.102 | **0.097** | **0.097** | 1% better [-1, 2] |
| Noisy | later | broken link | **0.144** | 0.174 | 0.177 | 2.804 | 19% better [16, 23] |
| Noisy | later | sensor fault | **0.122** | 0.127 | 0.162 | 0.514 | 25% better [21, 30] |

The best of versions 5, 6 and 7 and no repair is in bold. Other methods can still be better: with a lost sensor and a broken link in the test months, the old reading alone has an error of 0.418.

## Published benchmarks

| Method | Standard ETTh1 | SensorFault-Bench, no fault | Average of 8 faults | Worst fault |
|---|---|---|---|---|
| Version 7 | 0.063 | 0.099 | 0.122 | 0.173 |
| Version 6 | 0.094 | 0.098 | 0.122 | 0.173 |
| Version 5 | 0.061 | 0.103 | 0.135 | 0.185 |
| No repair | 0.055 | 0.102 | 0.125 | 0.191 |

## Why it did not beat version 5

We looked at this after the test, so it explains the result but does not prove a cause.

- **The networks still get the level wrong when the trusted week is old.** With a lost oil sensor in the test months, their error on normal data was 0.25 with a 14-day-old week and 1.69 with a 90-day-old one. Version 5's was 0.06 and 0.10.
- **The mix then passes this error on.** When something seems broken, version 7 moves part of the way towards the average of version 5 and the networks. With a lost sensor, a broken link and a 90-day-old week in the later months, this gave 0.63 against 0.30 for version 5.
- **The season checks were too kind.** On hidden seasons, version 7 had 7% less error than version 5 and was never more than 16% worse. Those checks cover one year only, and the test months were harder.

Version 7 did help when the oil sensor was noisy rather than lost, and on sensor faults in the later months.

## The Beijing check was stopped

The protocol planned eight runs on two Beijing stations. After the ETTh1 result, the check could no longer change which version is the main one, so it was stopped on 26 December after two runs. **Those two scores were not opened.** This is a change from the protocol, made after the ETTh1 result was known and before any Beijing score was seen.
