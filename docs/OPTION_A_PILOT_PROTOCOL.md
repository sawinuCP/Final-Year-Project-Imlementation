# Option A pilot protocol: one unknown faulty sensor

This protocol was written before the wider pilot was run. It decides whether a study of unknown-sensor fault finding is worth building.

## Question

If one of seven related traffic sensors is faulty and the system is not told which one, how much could a perfect fault finder improve the forecast over simple methods that need no finder?

## Fixed design

- **Data:** PEMS-BAY and METR-LA, 12 five-minute steps in and 12 out, all seven sensors forecast. Split 70/10/20 by time. Only training and validation rows are read.
- **Groups:** ten disjoint groups per dataset, each a target and its six nearest usable sensors. Targets come from a fixed random order (seed 2026) using training missingness only. The groups already explored, around 400069 and 773869, are excluded.
- **Faults:** outage, stuck, +10 mph offset, drift to +15 mph, 8 mph noise, one 30 mph drop in the last four steps. Each window has one fault on a random sensor. Only input history changes.
- **Models:** the same small neural network for every route, seeds 42 and 43, 15 epochs, with the epoch chosen on early validation. Scoring uses later validation after a 24-step gap.
- **Simple routes:** full model, always-neighbour, sensor dropout, fault augmentation, and the median of seven masked forecasts. Fault augmentation trains on the same fault types it is scored on, which makes it a deliberately strong baseline.
- **Upper reference:** a masked forecaster told which sensor is faulty.

## Pass rule

For each group, average MSE over the six faults and both seeds. Compare the upper reference with the **best** simple route for that group, chosen on the same scores. The pilot passes for a dataset if the upper reference is at least 10% better in more than half of its ten groups. **Both datasets must pass.**

If the rule fails, stop and discuss option B or a changed task. Do not adjust faults, groups or thresholds to pass.

The ridge find-and-hide route is exploratory and does not affect the decision.
