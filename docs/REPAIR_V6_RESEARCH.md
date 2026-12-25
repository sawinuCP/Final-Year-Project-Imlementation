# Version 6: research and first experiments

25 December 2026. Work in progress. Version 5 with its benchmark results is kept under the tag `repair-v5-benchmark`.

## What version 6 must improve

1. Repair makes noise and spike faults worse on SensorFault-Bench.
2. iTransformer wins on broken links when the target sensor is only noisy.
3. The old trusted reading wins on broken links in the standard test months when the target is lost.

## What the literature says

Read from abstracts and selected passages, not in full, except where noted as a search summary.

| Source | What it gives version 6 |
|---|---|
| [Environment-Adaptive Covariate Selection](https://arxiv.org/abs/2601.02322) (2026) | Learn when to keep or drop a sensor from the **prediction error of each subset**, not from a fault label. This is the closest theory to version 6. |
| [Exogenous Dropout](https://arxiv.org/abs/2607.05452) (2026) | Hiding whole sensors during training beat a purpose-built gate with a fallback in all three of its domains. The learned gate did not close when inputs were corrupted. Version 6 must be compared with this simple method. |
| [MuViS-C](https://arxiv.org/abs/2609.18396) (2026) | Every virtual sensor tested got much worse under faults. Each method that improved robustness cost some normal accuracy. |
| [Clean accuracy does not predict fault response](https://arxiv.org/abs/2612.19575) (2026) | Two networks with the same normal error had fault failure rates of 41% and 71%. Selection must look at faults, not only at normal error. |
| [SensorFault-Bench](https://arxiv.org/abs/2605.10822) (2026) | Training faults must be kept separate from the scored faults. |
| [Forecast combinations: a 50-year review](https://arxiv.org/abs/2205.04216) (search summary) | Weights from the joint errors of the forecasts (Bates and Granger, 1969). Weights learned with too much freedom often lose to simple ones. |

## Experiments so far

ETTh1 rows 0 to 11,520 only (training and validation months), one seed. **No test months were scored.** Period A trains on the first year and scores the later validation months. Period B trains on later rows and scores earlier ones.

| Idea | Result | Decision |
|---|---|---|
| A gate that learns all weights freely from forecast error | Much worse than version 5 (broken links 0.87 against 0.33, target lost). Its weights barely changed when a link broke, as the dropout paper reports | Dropped |
| A finder that also sees how far the forecasts disagree | No better on broken links, worse on offset faults | Dropped |
| Adding a simple network trained on damaged data | Normal error 0.34 against 0.12, and no gain when combined (one case tried) | Dropped in this form |
| **Risk weighting:** keep version 5's finder, add the trusted week and the target sensor alone as fallback forecasts, and choose weights with the lowest expected error, given how likely each sensor is broken and how far its forecasts disagree | About 3% lower error than version 5, averaged over all groups | Kept |
| **Risk weighting with fewer false alarms:** "nothing is wrong" counts 10 times more | About 5% lower error than version 5 | Kept, lowest average error so far |
| **The same, but version 5's rule when the finder is more than 80% sure** | About 3% lower error than version 5. Broken links, target lost, period A: 0.375, against 0.343 for version 5 and 0.487 without this rule | Kept as the balanced option |
| Adding the date, so the lost target can follow the season | Much worse with an old trusted week: one error rose from 0.42 to 1.93. One year of training data is too short | Dropped |
| iTransformer trained on damaged windows, averaged half and half with version 5 | Broken links, target lost: 0.343 to 0.226 (A) and 0.503 to 0.242 (B). But normal error rises, for example 0.146 to 0.233 (noisy, B) | Average dropped, network kept |
| Hiding 0%, 30% or 60% of the sensors while also training on damage | Very similar results | See the last rows |
| One iTransformer inside risk weighting, with its errors measured on months it was not trained on | Seed 1 looked good everywhere. Seed 2 was worse than version 5 on broken links in 2 of 4 cases, and 15% worse on normal data in one case | Not steady enough |
| Average of seven networks inside risk weighting | Better than one network with seed 2 | Kept |
| **The same seven networks trained only with sensor hiding, without simulated faults** | Level with or better than version 5 in every group with seed 2 | **Final design** |
| Training the finder with random extra level changes, so a new season looks normal | No help in period B (0.258 against 0.252), and normal error in period A rose from 0.124 to between 0.166 and 0.172 | Dropped |

Error of the final design with **seed 3, which was not used for any choice**. Lower is better. Period B is on a larger scale than in the first experiments, because the data is now standardised on that period's own training rows:

| | Lost A | Lost B | Noisy A | Noisy B | Real sensors A | Real sensors B |
|---|---|---|---|---|---|---|
| Normal, version 5 | 0.125 | 0.386 | 0.127 | 0.399 | 0.108 | 0.406 |
| Normal, plain average | 0.113 | 0.510 | 0.128 | 0.517 | 0.105 | 0.456 |
| Normal, version 6 | 0.107 | 0.384 | 0.114 | 0.390 | 0.103 | 0.377 |
| Broken links, version 5 | 0.323 | 0.485 | 0.200 | 0.459 |  |  |
| Broken links, plain average | 0.198 | 0.492 | 0.168 | 0.509 |  |  |
| Broken links, version 6 | 0.210 | 0.453 | 0.179 | 0.419 |  |  |
| Sensor faults, version 5 | 0.322 | 0.525 | 0.220 | 0.489 | 0.203 | 0.488 |
| Sensor faults, plain average | 0.167 | 0.521 | 0.171 | 0.517 | 0.196 | 0.496 |
| Sensor faults, version 6 | 0.184 | 0.445 | 0.159 | 0.408 | 0.195 | 0.421 |

Version 6 is better than version 5 in all 16 columns and groups above. The gain is small on normal data in period B and on broken links with a lost target in period B.

**The plain average is a serious rival.** In period A it beats version 6 on broken links. In period B it is clearly worse. Version 6's advantage is that it is steady across both periods, not that it wins everywhere.

**Why it works.** The networks alone are worse than version 5 on normal data, but they make different mistakes, so they help when the readers cannot be trusted. The measured errors decide how much share they get.

## A fair final test

**No unseen ETTh1 data is left.** Every ETTh1 month was scored for versions 3 to 5. So:

- **Choices** use only rows 0 to 11,520, as above.
- **Main result:** one scoring on the ETTh1 test and later months after the design is frozen, reported as a repeated test and not as unseen data. SensorFault-Bench is also scored once, after freezing.
- **Unseen check:** the reserved Beijing data (last year of Tiantan and Huairou, and six stations never used) could be scored once. This would be a check only, since ETTh1 is the main dataset.
