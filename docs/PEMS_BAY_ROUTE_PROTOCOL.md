# Frozen PEMS-BAY forecast-route comparison

This protocol was written **before the full Colab run**. The fixed task comes from [PEMS-BAY feasibility](PEMS_BAY_FEASIBILITY.md): sensor `400069`, its six selected graph neighbors, and the artificial `stuck_at_first` fault. The 20% chronological test period stays unopened. The CPU `--quick` run checks wiring only and is not used for method selection.

## Question and prior method

The earlier synthetic route experiment showed that the original PICA representation can remove useful target signal, and that directly decoding a predicted `Z_e` channel damages the clean forecast. The previous full synthetic model did not beat a raw detector plus sensor-only fallback. The question here is narrower: **can a learned route combine target-history and neighbor information while remaining accurate when the target sensor becomes stuck?**

The new two-branch route encodes target history and six-neighbor history separately, concatenates those learned features, and passes them through **one clean-target forecast head**. This avoids summing an environmental decoder into the output. The branches are called *target* and *neighbor* because neither is proven causally invariant or environmental. This is a forecast precursor, not the final VIAE/monitor/projector claim.

## Fixed data, training, and routes

- PEMS-BAY speed CSV and DCRNN distance graph must match the hashes in [the screen](PEMS_BAY_FEASIBILITY.md). The runner verifies the selected target, selected fault, passing later-damage rule, source hash, and 70/10/20 split before training.
- Input: 12 historical five-minute steps of the selected target plus six neighbors. Output: its next 12 standardized speed values. The target fault changes **historical input only**; future labels are unchanged. Zeros/nonfinite readings are missing; input forward fill is causal, scaling uses training data, and windows with any missing future target are excluded for every route.
- **Five routes:** `raw_full` and `raw_target_dropout` are the same two-layer MLP with/without a per-window 50% whole-target-history mask during training. `neighbor_only` is the same MLP family but receives only six neighbors. `two_branch` and `two_branch_target_dropout` share one target/neighbor feature-fusion architecture, again with/without the same 50% training mask. Dropout uses a standardized zero (training target mean), without a mask indicator. All routes predict the clean target directly and report parameter counts.
- Seeds **42 and 43**; each route is trained from scratch for **10 epochs**, batch size 128, Adam learning rate 0.001 and weight decay 0.00001. The epoch with the lowest **equal-weight average of normal and stuck-fault MSE on early validation** is selected for that route. The selected checkpoint is evaluated once on separated later validation, after the 24-step gap. The `--quick` mode runs one epoch and two training batches and scores a small validation subset solely to check code paths.
- Report standardized MSE and raw speed MAE for normal, stuck fault, and complete target-history outage. Compare with the fixed ridge full, neighbor-only, raw-gated, and constant controls from `runs/pems_bay_fault_screen.json` / `runs/pems_bay_feasibility.json`. The models here have different parameter counts, so report those counts; the with/without-dropout comparisons within each architecture are matched.

## Decision rule

The two-branch route warrants **further method development** only if **both seeds** meet these development screens on separated later validation:

1. Normal MSE is at most **1.2×** the same-seed `raw_full` MSE.
2. Stuck-fault MSE is at most **0.9×** the better of the same-seed `raw_target_dropout` and `neighbor_only` MSE.
3. No severe target-outage regression versus the same-seed `neighbor_only` route (at most **1.2×** its outage MSE).

Report every continuous result even if these thresholds fail. A passing route would show that signal-preserving fusion is worth studying further. It would **not** establish a live detector, orthogonal intervention, causal disentanglement, calibration, or general OOD robustness. If the simple dropout or neighbor-only route wins, use it as a required control and do not add a latent projector to rescue the claim without a new, predeclared rationale. No post-hoc fault magnitude, target, epoch objective, or later-validation threshold changes are allowed for this run.

## Reproduce

On a CPU with the PEMS-BAY source files and fixed screen JSONs already available:

```powershell
python scripts/run_pems_bay_routes.py --quick --device cpu --output-dir runs/pems_bay_routes_smoke
```

For the full GPU experiment, run the single code cell in [Run_PEMS_BAY_Routes_Colab.ipynb](../notebooks/Run_PEMS_BAY_Routes_Colab.ipynb). It clones the pushed `v2-impls` branch, verifies downloads by SHA-256, recreates the fixed screen, runs seeds 42/43, and downloads `causaltsf_pems_bay_routes_results.zip`. **The user performs this Colab run after the branch is pushed.** The ZIP contains the manifest, screen results, per-seed route scores and trained checkpoints; raw data are not included.
