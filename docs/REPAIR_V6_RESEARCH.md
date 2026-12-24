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
| Training the finder with random extra level changes, so a new season looks normal | No help in period B (0.258 against 0.252), and normal error in period A rose from 0.124 to between 0.166 and 0.172 | Dropped |

Error of the version with the lowest average error (without the 80% rule) against version 5, lower is better:

| | Lost A | Lost B | Noisy A | Noisy B | Real sensors A | Real sensors B |
|---|---|---|---|---|---|---|
| Normal, version 5 | 0.124 | 0.193 | 0.124 | 0.146 | 0.109 | 0.252 |
| Normal, new | 0.118 | 0.167 | 0.117 | 0.140 | 0.106 | 0.204 |
| Broken links, version 5 | **0.343** | 0.503 | **0.194** | 0.204 | | |
| Broken links, new | 0.487 | **0.391** | 0.221 | 0.203 | | |
| Sensor faults, version 5 | 0.286 | 0.251 | 0.208 | 0.194 | 0.196 | 0.253 |
| Sensor faults, new | 0.263 | 0.233 | 0.178 | 0.186 | 0.191 | 0.230 |

**Not solved:** broken links are worse than version 5 in period A. That is the project's main problem, so this is not yet an improvement we can accept.

**Useful finding:** with real, undamaged sensors in period B, version 5's repair raises the error from 0.140 to 0.252. The finder mistakes an unfamiliar season for a fault. This may also be why repair hurts under noise and spikes.

## Next steps

1. Close the remaining gap on broken links in period A. The 80% rule closes most of it.
2. Find another way to stop the finder from calling a new season a fault. Random level changes did not work.
3. Try iTransformer with sensor hiding as one of the combined forecasts, and as a baseline.
4. Repeat with five seeds, then freeze the design and write the test rules.

## A fair final test

**No unseen ETTh1 data is left.** Every ETTh1 month was scored for versions 3 to 5. So:

- **Choices** use only rows 0 to 11,520, as above.
- **Main result:** one scoring on the ETTh1 test and later months after the design is frozen, reported as a repeated test and not as unseen data. SensorFault-Bench is also scored once, after freezing.
- **Unseen check:** the reserved Beijing data (last year of Tiantan and Huairou, and six stations never used) could be scored once. This would be a check only, since ETTh1 is the main dataset.
