# CausalTSF-Repair v5: frozen final test protocol

Written and committed on 24 December 2026, before any model was scored on the final data below.

## What is new, and the extra information it needs

Version 4 saw only the last 96 hours. Version 5 also gets the last **trusted week** of all seven sensors: seven days of readings that ended 14, 45 or 90 days before the forecast, for example at the last maintenance visit. It also knows how old that week is. **This is information that version 4 did not have, so v5 and v4 errors must not be compared as if only the model changed.** Every baseline below gets the same extra information.

## System

1. **Readers.** Linear formulas estimate how far the target has moved since the trusted week from how far the other sensors have moved. One reader uses every sensor. Seven more each ignore one sensor. All combinations of sensors are averaged, weighted by blocked cross-validation error on the training data. A second linear step gives the shape of the next 96 hours.
2. **Finder.** Five small networks compare the current window with the trusted week and give a probability to "nothing is wrong" and to each sensor. They are trained on normal data that we damage. The probability is then adjusted by how believable each reader's implied change is for that age.
3. **Repair.** The forecast is the average of the readers, weighted by those probabilities.

The code is `src/repair_v5/`, the runner `scripts/run_repair_v5.py` and the scoring `scripts/summarise_repair_v5.py`, all as in the commit that adds this file.

## Baselines

- **Old reading:** repeat the average target level of the trusted week.
- **Faded memory:** old reading pulled towards the long-term average as it ages.
- **Network** and **fault training:** a neural forecaster with the trusted week as input, without and with damaged training data.
- **No repair:** the reader that uses every sensor.
- **Plain averaging:** the average or median of all readers, with no finder.
- **Perfect finder:** v5 told the true sensor. A reference, not a competitor.

## Final data, used once

| Set | Target | Rows scored | Never used before for |
|---|---|---|---|
| ETT station 2, later period | oil temperature | 14,400 to 17,419 | any scoring. Its earlier periods were used in development |
| Beijing Nongzhanguan, Wanshouxigong, Gucheng, Changping | ozone | last year, March 2016 to February 2017 | any training or scoring |

The four Beijing stations are the ones with the fewest missing readings among the ten not used in development. That rule uses only the share of missing readings. The Beijing models are trained again for each station on its first two years. Hours when ozone was not measured are not scored.

The last year of Tiantan and Huairou and the other six Beijing stations are not scored, and stay unused.

## Task

96 hours in, 96 hours out. The first sensor (HUFL or PM2.5) carries a simulated copy of the target, which then breaks in four ways: sign flip, inversion, lagged inversion and lost link. Six sensor faults on a random sensor: outage, stuck, offset, drift, noise and spike.

**Main case:** the target sensor is lost. **Easier case:** it works with a calibration error of 0.3 standard deviations. Seeds 1 to 5. Every fourth window. Error is mean squared error in training standard deviations (of the square root for ozone), averaged over the three ages.

## Pass rules, applied to each of the five sets and both cases

1. **Broken shortcuts, against no repair:** error at least 20% lower in the main case, and at least 5% lower in the easier case.
2. **Broken shortcuts, against the old reading:** lower error.
3. **Broken shortcuts, against fault training:** lower error.
4. **Broken shortcuts, against plain averaging:** lower error.
5. **Normal data:** at most 2% higher error than no repair.
6. **Sensor faults:** no higher error than no repair.

Rules 1 to 4 also need a 95% interval above zero. Intervals resample 16-day stretches of time.

**Overall claim.** For each rule and case, we say v5 "does" it only if at least four of the five sets pass. Every result is reported, pass or fail. The test is run once, and the design is not changed afterwards.

## What development showed

Five seeds, on ETT station 1 (test and later periods), ETT station 2 (test period), Tiantan and Huairou (test period). These sets were used to choose the design, so the results are optimistic. 55 of 60 checks passed, before intervals.

| Cut in error on broken shortcuts, main case | Station 1 test | Station 1 later | Station 2 test | Tiantan | Huairou |
|---|---|---|---|---|---|
| against no repair | 83% | 93% | 51% | 35% | 42% |
| against old reading | **-142%** | 24% | **-12%** | 58% | 40% |
| against fault training | 21% | 50% | 39% | 20% | **-5%** |

- **The old reading may win on station 2.** Oil temperature there moves slowly, so an old average is hard to beat. Rule 2 may fail.
- **Fault training is better on normal ozone data** (Huairou 0.46 against 0.52), and may win on broken shortcuts too.
- **The easier case is close on ozone.** The gain over no repair was 3.8% and 5.5%, against the 5% limit in rule 1.
- **Station 2 has only 126 days**, so its intervals will be wide.

## Known limits

- The shortcut and the faults are simulated. Only the sensor data is real.
- The finder is trained on reversed and lost links, which are close to some of the test breaks. Fault training sees the same damage.
- The Beijing stations share the same city and weather, so they are not four independent tests.
- The trusted week is assumed to be correct. A wrong trusted week is not tested.
