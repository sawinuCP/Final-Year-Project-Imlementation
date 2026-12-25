# CausalTSF-Repair v6: final test result

25 December 2026. All 20 planned runs finished without errors (four tasks, five seeds). The design and rules were committed first (`a23119a`, [REPAIR_V6_PROTOCOL.md](REPAIR_V6_PROTOCOL.md)) and not changed afterwards. Every number is in [repair_v6_summary.json](results/repair_v6_summary.json).

## Answer

- **Version 6 is not a better version overall.** It passes 3 of its 9 rules. On our own task in the test months it is worse than version 5.
- **It is better on SensorFault-Bench.** It beats version 5 and the forecast without repair there.
- **It always beats the iTransformers on broken links**, in all four sets.
- **Version 5 should stay the main version.**

This was a repeated test on ETTh1, not an unseen one. All errors are mean squared error for oil temperature, 96 hours ahead. Lower is better. Brackets are 95% intervals.

## Rules

| Rule | Result | Verdict |
|---|---|---|
| 1. Broken links, at least 10% below version 5 | 0 of 4 sets | **Fail** |
| 2. Broken links, below both iTransformers | 4 of 4 sets | **Pass** |
| 3. Broken links, below old reading and last value | 0 of 4 sets | **Fail** |
| 4. Sensor faults, at least 10% below version 5 | 2 of 4 sets (both later months) | **Fail** |
| 5. Broken links and sensor faults, below the plain average | 0 of 4 sets | **Fail** |
| 6. Normal data, at most 2% above no repair | 0 of 4 sets | **Fail** |
| 7. Standard ETTh1, at most 2% above no repair | 69% above | **Fail** |
| 8. SensorFault-Bench, average fault below version 5 and no repair | 0.122, against 0.135 and 0.125 | **Pass** |
| 9. SensorFault-Bench, worst fault below version 5 | 0.173 against 0.185 | **Pass** |

Rules 1 to 6 need at least three of the four sets.

## Our own task

| Oil sensor | Months | Data | Version 6 | Version 5 | No repair | Sensor-hiding iTransformer | Plain average | Old reading | Last value | Version 6 against version 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Lost | test | normal | 0.194 | **0.074** | 0.079 | 0.904 | 0.319 | 0.418 | 1.966 | 161% worse [84, 263] |
| Lost | test | broken link | 0.913 | 0.981 | 5.845 | 0.974 | 0.941 | **0.418** | 1.966 | 7% better [-1, 14] |
| Lost | test | sensor fault | 0.373 | **0.325** | 0.507 | 0.913 | 0.442 | 0.418 | 1.966 | 15% worse [-4, 31] |
| Lost | later | normal | 0.100 | **0.096** | 0.097 | 0.264 | 0.133 | 0.261 | 0.995 | 4% worse [-4, 18] |
| Lost | later | broken link | 0.227 | **0.190** | 2.842 | 0.285 | 0.199 | 0.261 | 0.995 | 19% worse [-2, 45] |
| Lost | later | sensor fault | **0.166** | 0.256 | 0.588 | 0.268 | 0.179 | 0.261 | 0.995 | 35% better [30, 40] |
| Noisy | test | normal | 0.156 | **0.070** | 0.079 | 0.651 | 0.239 | 0.418 | 0.248 | 123% worse [71, 198] |
| Noisy | test | broken link | 0.458 | 0.331 | 5.765 | 0.611 | 0.416 | 0.418 | **0.248** | 39% worse [22, 56] |
| Noisy | test | sensor fault | 0.275 | **0.170** | 0.445 | 0.703 | 0.312 | 0.418 | 0.517 | 62% worse [36, 89] |
| Noisy | later | normal | 0.102 | **0.097** | **0.097** | 0.211 | 0.120 | 0.261 | 0.297 | 5% worse [-6, 23] |
| Noisy | later | broken link | 0.174 | 0.178 | 2.804 | 0.212 | **0.165** | 0.261 | 0.302 | 3% better [-14, 16] |
| Noisy | later | sensor fault | **0.127** | 0.162 | 0.511 | 0.235 | 0.146 | 0.261 | 0.547 | 22% better [8, 33] |

The interval in the last column is for the direction named in the cell. A negative number means the opposite direction is possible.

## Published benchmarks

| Method | Standard ETTh1 | SensorFault-Bench, no fault | Average of 8 faults | Worst fault |
|---|---|---|---|---|
| **Version 6** | 0.094 | **0.098** | 0.122 | 0.173 |
| Version 5 | 0.061 | 0.103 | 0.135 | 0.185 |
| No repair | **0.055** | 0.102 | 0.125 | 0.191 |
| Sensor-hiding iTransformer (7 networks) | 0.192 | 0.118 | 0.132 | 0.179 |
| Fault-trained iTransformer (7 networks) | 0.462 | 0.182 | 0.190 | 0.230 |
| Plain average | 0.097 | 0.099 | **0.121** | **0.171** |
| DLinear * | 0.068 | 0.100 | 0.127 | 0.189 |
| PatchTST * | 0.056 | 0.103 | 0.131 | 0.189 |
| iTransformer * | 0.057 | 0.101 | 0.132 | 0.188 |

\* From the version 5 benchmark: separate runs with their own random faults, so small gaps mean little.

On SensorFault-Bench the plain average is as good as version 6, so the gain comes from adding the networks, not from the risk weighting. No interval was planned for rules 8 and 9.

## Why it failed

**What is measured.** The added networks break down in the test months. With the oil sensor lost and nothing broken, their error is 0.904, against 0.074 for version 5. Version 6 still gives them some weight. Version 6 learns its weights from training months, and there the networks looked more useful.

**The likely reason.** The test months are much colder than the training year:

| Rows | Dates | Mean oil temperature |
|---|---|---|
| Training | July 2016 to June 2017 | 17.1 |
| Development period A | August to October 2017 | 13.2 |
| Development period B | August to October 2016 | 22.4 |
| Test | October 2017 to February 2018 | 4.8 |
| Later | February to June 2018 | 8.4 |

In the test months, 61% of readings are below the lowest 5% of the training year. Networks often fail outside the range they were trained on. This fits the results, but we did not test it separately.

**The weakness in our own checking.** Both development periods fall in August to October. Version 6 was better than version 5 in all 16 development comparisons, but no cold months were among them. Three seeds could not show this, because every seed used the same months.

## What can be claimed

- **Supported:** both versions cut the very large error that a broken link causes without repair. Version 6 cuts it by 84% to 94%.
- **Supported:** adding sensor-hiding networks helps on SensorFault-Bench, and for sensor faults in the later months.
- **Not supported:** that version 6 is better than version 5, that risk weighting is better than a plain average on broken links, or that version 6 is safe on normal data.

## If there is a next version

- Choose the design on months from all seasons, including winter 2016 to 2017.
- Limit how much weight the networks get when readings leave the training range.
- ETTh1's test months have now been scored for versions 3 to 6, so they cannot confirm a new version. The Beijing data kept aside is still unscored.
