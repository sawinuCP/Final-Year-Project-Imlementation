# PEMS-BAY real-sensor feasibility and fixed fault screen

This is the **one additional independent dataset screen** allowed by the [research decision plan](RESEARCH_DECISION_PLAN.md) after the METR-LA fault failed later confirmation. It uses real traffic speeds with **artificial sensor faults**. It establishes a useful benchmark task, not a causal repair result.

## Source and protocol

- Speeds: [PEMS-BAY CSV](https://zenodo.org/records/5146275/files/PEMS-BAY.csv?download=1), 52,116 five-minute rows and 325 sensors. Local SHA-256: `c39dc8f5f3a7f1e9e9deeab1f3fdfa7b87d2b4e45b4075d4c3bd3c62c3051ef2`.
- Neighbors: [DCRNN PEMS-BAY distance table](https://github.com/liyaguang/DCRNN/blob/master/data/sensor_graph/distances_bay_2017.csv), SHA-256 `e5feed06bfa1ba4c554a946d0e03d99f2018365eec5a8f28fd8504dea9d082b5`. The [DCRNN task](https://github.com/liyaguang/DCRNN) forecasts 12 five-minute steps from 12 historical steps.
- The **same protocol as METR-LA** was used: 70/10/20 chronological train/validation/test; first eight training-eligible targets; six nearest graph sensors; fixed ridge alpha 100; zero/nonfinite treated as missing; causal forward fill and training-only mean/scaling; fully observed future labels only. Early validation selects the target and fault. A 24-step gap separates it from a one-time later-validation audit. Test is sealed. See [METR-LA protocol](METR_LA_FEASIBILITY.md) and `scripts/screen_metr_la_feasibility.py` / `scripts/screen_metr_la_faults.py`.
- The target-selection rule requires neighbor-only MSE ≤0.75× constant MSE, full-model target-outage MSE ≥1.5× full-model normal MSE, and neighbor-only MSE below outage MSE. Of passing candidates, the lowest early neighbor/constant ratio wins. The fault order is lag 2 steps, +5 mph offset, then stuck at the first history value; select the first with early full-model damage ≥1.5×.

The two local result files are `runs/pems_bay_feasibility.json` and `runs/pems_bay_fault_screen.json` (Git-ignored). Reproduce with:

```powershell
python scripts/screen_metr_la_feasibility.py --dataset-name PEMS-BAY --csv data/raw/PEMS-BAY.csv --distances data/raw/distances_bay_2017.csv --output runs/pems_bay_feasibility.json
python scripts/screen_metr_la_faults.py --dataset-name PEMS-BAY --csv data/raw/PEMS-BAY.csv --feasibility runs/pems_bay_feasibility.json --output runs/pems_bay_fault_screen.json
```

## Results and decision

Early validation selected target **400069**, with graph neighbors `400372`, `402367`, `400206`, `400895`, `400586`, `400172`. Its training missing fraction is 0. The 2,594 early and 2,571 later scored windows all have observed future target readings.

| Route for target 400069 | Early MSE | Later MSE | Later speed MAE |
|---|---:|---:|---:|
| Full model, normal history | 0.107 | **0.106** | 3.100 mph |
| Full model, target history masked at inference | 0.530 | **0.565** | 9.128 mph |
| Six neighbors only, trained without target history | 0.144 | **0.165** | 3.965 mph |
| Constant training mean | 1.060 | **1.145** | 13.257 mph |

The outage raises later error **5.34×**, while neighbors retain useful signal. Among the fixed faults, early damage ratios were 1.222× (lag), 1.236× (offset), and **2.660× (stuck)**. The chosen stuck fault raised later full-model MSE to **0.273**, or **2.581×** normal error. This passes the predeclared 1.5× confirmation rule. The task is therefore suitable for the next **development** study; no further dataset or fault search is justified by this screen.

The simple raw detector predicts target history from neighbors with a train-fitted ridge model, scores squared disagreement, and sets its threshold at the early normal-validation 99th percentile. It switches flagged windows to the neighbor-only forecast:

| Later route | Normal MSE | Stuck-fault MSE |
|---|---:|---:|
| Full model with no gate | 0.106 | 0.273 |
| Always use neighbors | 0.165 | 0.165 |
| Raw detector plus neighbor fallback | 0.114 | 0.193 |

The raw detector had **0.542 AUROC** on later normal-versus-fault windows, a **1.63%** normal flag rate and **5.72%** fault flag rate. Its gated forecast improves on the broken full model but is worse than always using neighbors on the fault. Its low AUROC limits any claim of reliable fault detection. The future target is used **only for scoring**; neither the fault, detector nor threshold sees it.

**Next decision:** freeze this target, stuck fault, split, baseline and primary metrics before another model run. First diagnose which windows incur the damage and whether a history-only detector can distinguish them. Then compare a signal-preserving latent route and simple whole-target-channel dropout against the full/neighbor/raw-gate controls at equal data and tuning budgets. Train on the 70% training period; use early validation for choices and separated later validation for development audit. Keep the 20% test unopened until the method is fixed. A result on this single selected target and artificial fault would support **fault robustness under a defined intervention**, not causal identification or general OOD self-repair.

The zero-as-missing convention and complete-label filtering are assumptions. Report them and the excluded-window rate in any final benchmark. Since the fault and target were selected using validation, the later validation segment is a useful separated audit but **not** an independent confirmatory test. A final claim needs a frozen method, multiple seeds/targets or another independent setting, and fair simple baselines.
