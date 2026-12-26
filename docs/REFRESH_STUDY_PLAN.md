# How often must the trusted week be refreshed? Plan

Written on 26 December 2026, before the study was run.

**Question.** Version 5 needs one trusted week of readings. How old may that week be before the forecast stops being useful?

**What kind of study this is.** It describes the frozen version 5 on ETTh1. It is not an unseen test: these months were scored before, and scores at 14, 45 and 90 days were already known. No setting of version 5 is changed or chosen here.

**Design**

- Version 5 as committed, trained as in its own test (`scripts/run_repair_v5.py`), seeds 1 to 5, oil sensor lost or noisy, ETTh1 test and later months.
- The same forecast windows are scored with a trusted week that is 7, 10, 14, 21, 30, 45, 60, 75 and 90 days old, with the same random faults at every age.
- Three kinds of data: normal, four broken links, six sensor faults.
- Compared with no repair, the old reading, and faded memory (the old reading pulled towards the average).

**From age to refresh interval.** If the week is refreshed every R days, its age runs from 7 to 7 + R days. The error for R is the average error over those ages, with straight lines between the measured ages. R is 7, 14, 21, 30, 45, 60 and 83 days.

**What we report, fixed in advance**

1. The error at each age and for each refresh interval, for every case, period and kind of data.
2. **The longest safe interval:** the longest R for which version 5's average error on broken links is at most 1.5 times its error when refreshed every 7 days, in that set and for every shorter R too. The 1.5 is our own choice, so we also show 1.25 and 2.
3. Whether version 5 beats the old reading, faded memory and no repair at each interval.
4. 95% intervals that resample 16-day stretches of time.

**Limits.** One transformer, simulated faults, about two years of data. The trusted week is assumed correct. The answer is for this station and should not be read as a general rule.
