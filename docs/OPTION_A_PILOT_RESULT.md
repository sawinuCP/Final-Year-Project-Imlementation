# Option A pilot result: the gate failed

The [protocol](OPTION_A_PILOT_PROTOCOL.md) was committed as `e1abdea` before this run. Only validation data was scored. **Neither dataset passed**, so unknown-sensor fault finding should not be built in the form first proposed.

## Decision result

| Later validation MSE, mean of ten groups and two seeds | PEMS-BAY clean | PEMS-BAY faults | METR-LA clean | METR-LA faults |
|---|---:|---:|---:|---:|
| Full model | 0.494 | 0.780 | 0.523 | 0.594 |
| Always neighbour | 0.821 | 0.989 | 0.651 | 0.703 |
| Sensor dropout | 0.480 | 0.742 | 0.525 | 0.581 |
| Median of masked forecasts | 0.474 | 0.727 | 0.522 | 0.575 |
| Fault augmentation | 0.486 | 0.559 | 0.525 | 0.562 |
| Perfect finder (upper reference) | 0.494 | 0.535 | 0.523 | 0.555 |
| Ridge find-and-hide (exploratory) | 0.594 | 0.759 | 0.534 | 0.599 |

The upper reference had to beat the best simple route by 10% in more than half of the groups. It did so in **3 of 10** PEMS-BAY groups and **0 of 10** METR-LA groups. Fault augmentation was the best simple route in all 20 groups.

A network trained on examples of the faults therefore handles them almost as well as one told which sensor is broken.

## Exploratory check: unseen fault types

This was run **after** the gate failed, with seed 42 only, and cannot reverse the decision. Fault augmentation was trained on five fault types and scored on the sixth.

| Dataset | Groups with at least 10% headroom | Range of headroom |
|---|---:|---:|
| PEMS-BAY | 7 of 10 | 5.6% to 31.9% |
| METR-LA | 0 of 10 | -0.5% to 7.7% |

Headroom reappears on PEMS-BAY when the fault type is new, but not on METR-LA. This is a hypothesis for a new protocol, not evidence of success.

## Limits

- Small networks, one fault per window, simulated faults and seven-sensor groups.
- The headroom depends on the masked forecaster used as the upper reference. A stronger one could show more.
- No finder was shown to reach the upper reference. The simple ridge finder was worse than sensor dropout on faults.

## Reproduce

```powershell
python scripts/pilot_unknown_sensor_fault.py --dataset PEMS-BAY --output runs/pilot_pems.json
python scripts/pilot_unknown_sensor_fault.py --dataset METR-LA --output runs/pilot_metr.json
python scripts/pilot_unseen_fault_check.py PEMS-BAY
```
