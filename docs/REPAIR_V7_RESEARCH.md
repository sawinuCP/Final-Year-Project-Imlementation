# Why version 6 was not better than version 5, and what version 7 does about it

26 December 2026. Development notes. All numbers are for oil temperature on ETTh1 rows 0 to 11,520 unless stated. Error is mean squared error.

## The question

Version 6 beat version 5 in all 16 development comparisons and then lost the final test ([REPAIR_V6_RESULT.md](REPAIR_V6_RESULT.md)). Why?

## What we checked

We hid each season of the first 16 months from training and scored on it: autumn, winter, spring and late summer. Version 6's own checks had only used August to October.

| Possible cause | Check | Finding |
|---|---|---|
| Cold months outside the training range | Hide winter | **Not the cause.** Version 6 did better than version 5 there |
| Networks get the level wrong when the trusted week is old | Compare expected and real error by age, in hidden spring | **Yes.** Expected 0.20 to 0.23, real 0.64 to 0.89. The test months show the same: 0.25 against up to 1.25 |
| Training windows overlap the months used to measure errors | Remove every overlapping window | **Not the main cause.** The old networks still looked too good (0.19 expected, 0.88 real) |
| Networks memorise absolute levels | Remove levels from the input | **Not enough alone** |

So version 6 gave weight to networks because it expected errors from them that were several times too small.

## What helped

Letting the networks only correct a safe forecast cut their error in hidden spring from 0.575 to 0.415 (sensor lost) and from 0.597 to 0.363 (sensor noisy), with one network and one seed. It made some other cases worse, such as hidden winter with the sensor lost (0.479 to 0.601). With this change and the stricter error measurement, version 6's risk weighting became safe in all seasons.

## What we dropped

- **Weights for the worst block of months** instead of the average block: no gain.
- **Leaving the networks out:** about the same on normal data, clearly worse on broken links (1.006 against 0.942 of version 5's error).
- **Networks alone or a plain average:** better on broken links in some seasons, but 34% and 8% worse on normal data.
- **Other penalty and prior strengths, and a push towards equal weights:** differences of about 1%, too small to trust.

## Related work

We read the abstracts of these papers, not the full texts.

- Safe combination: [maximin aggregation](https://arxiv.org/abs/1406.0596), [maximum risk minimisation](https://arxiv.org/abs/2512.10445), [equal weights and worst-case regret](https://arxiv.org/abs/2612.38648), [downside-controlled forecast combination](https://arxiv.org/abs/2609.29096), [generalised Gibbs weighting](https://arxiv.org/abs/2608.28116).
- Level errors in networks: [why transformers fail to forecast](https://arxiv.org/abs/2510.09776).

These papers support the general ideas of combining safely and handling the level separately. The exact design is our own.
