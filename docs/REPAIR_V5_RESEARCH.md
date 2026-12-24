# Research for version 5 (24 December 2026)

Version 4 is kept unchanged under the tag `repair-v4`.

## Why station 1 did better than station 2

**Measured on the version 4 models:**

| | Station 1 | Station 2 |
|---|---|---|
| Largest change in the average of the other sensors, training to test (training standard deviations) | 0.6 | 2.9 (MULL), 2.6 (HULL) |
| Change in average oil temperature, validation to test (same unit) | -0.8 | -1.9 |
| Warning rate on flips with a new rhythm, validation months | 100% | 95% to 97% |
| Warning rate on the same break, test months | 100% | 62% to 72% |
| Typical "nothing is wrong" probability on normal data, validation then test | 0.83, then 0.90 | 0.66 to 0.78, then 0.19 to 0.23 |

The warning rows use the models of three seeds. On station 2 the finder worked in the earlier months and got worse in the test months, when even normal data looked unusual to it.

**Likely, not proven:** the large change in the other sensors causes this, because the finder learned how sensors agree from the first year only. The station 2 error without repair may also be larger because its oil temperature moved further.

## Main problem to solve

With the oil sensor lost, version 4 behaves as if the oil temperature had never been measured. The other sensors cannot tell it the level, so even a perfect finder loses to the constant average. A sign flip also looks like a normal reading, just at another temperature.

Zuo and Wang describe the same limit: if two changes leave the same trace in the inputs, no rule can choose correctly from those inputs, and information from outside them is needed.

## Best sources

Abstracts were read for all of these, and parts of the full text for the first three. None of their code has been run here yet.

| Source | What it gives this project |
|---|---|
| [Environment-Adaptive Covariate Selection](https://arxiv.org/abs/2601.02322) (Zuo and Wang, 2026) | Closest theory. Proxies help while their link is stable and hurt when it breaks. Learns when to drop them, and says when that is impossible. |
| [SensorFault-Bench](https://arxiv.org/abs/2605.10822) (NeurIPS 2026, [code](https://github.com/awindmann/SensorFault-Bench)) | Standard test with 8 sensor faults on 4 real datasets, including ETTh1. Training faults are kept separate from test faults. It has no test for broken shortcuts. |
| [SRAF-ID](https://doi.org/10.3390/s26165263) (Sensors, 2026, [code](https://github.com/PengLuis/sensor-reliability-aware-traffic-monitoring/releases/tag/v1.1.0)) | Closest repair method. Repairs traffic sensors without fault labels. Its gains are 5.7% on METR-LA and 2.4% on PEMS-BAY, which shows what is realistic. |
| [GRU-D](https://arxiv.org/abs/1606.01865) (2018) | Uses the time since the last reading, and trusts old readings less. |
| [One Masked Model](https://arxiv.org/abs/2403.16153) (IJCNN 2024) | One model finds and corrects faulty sensors. |
| [Latent Channel Completion](https://arxiv.org/abs/2611.31575) (2026) | Fills in failed sensors inside the network. Needs to be told which ones failed. |
| [ChannelTokenFormer](https://arxiv.org/abs/2506.08660) (ICLR 2026) | Forecasts with missing blocks and uneven sensors. |
| [Delay-aware audit of test-time adaptation](https://arxiv.org/abs/2610.12232) (2026) | Four popular online-updating methods gave at most 0.5% on four of five datasets. A reason not to build version 5 on them. |
| [Virtual temperature sensors for transformers](https://arxiv.org/abs/2608.13260) (2026) | Heat equations with a neural network. Needs outside air temperature, which the ETT data does not have. |

**Gap that still looks open:** none of the papers found tests a system that finds by itself that a shortcut has broken, picks the sensor, and repairs the forecast. This was a wide search, not a systematic review.

## Version 5 idea: a trusted memory

A real station still knows the last good oil temperature from before the sensor was lost. Version 5 keeps that old reading and its age.

Quick check with no model, only the average of three trusted days, 28 days old. Error in MSE:

| Data | Constant average | 28-day-old reading |
|---|---|---|
| Station 1, old test months | 1.97 | 0.16 |
| Station 1, later months | 0.99 | 0.19 |
| Station 2, test months | 1.60 | 0.46 |

The memory can do two jobs: give the repair a level to fall back on, and show the finder that a flipped sensor contradicts what was known.

**This changes the task**, from "oil temperature is unknown" to "oil temperature was last known some weeks ago". It must be stated openly. Every baseline must get the same memory, and the old reading alone becomes a baseline that version 5 has to beat.

## Data for a fair test

- **Station 2, later months:** the only ETT data never scored.
- **Beijing Multi-Site Air Quality** ([UCI](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data), CC BY 4.0, 7.8 MB): 12 stations, hourly, four years. Would show whether the idea works outside transformers. Not downloaded yet.
