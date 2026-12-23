# PEMS-BAY final time-holdout result

**Status before one-time test:** protocol and runner frozen. Fill this page from `runs/pems_bay_final_test.json` after the single execution. Do not change the protocol in response to the scores.

## Provenance and coverage

Record test-run commit, script/protocol commit, source CSV and checkpoint-archive hashes, test row range, possible/scored/excluded windows, CPU/software environment, and whether any model or threshold was changed after the freeze.

## Primary table

Report seed 42 and 43 separately. For each of `raw_full`, `raw_target_dropout`, `neighbor_only`, `two_branch`, `two_branch_target_dropout`, `variance_gate`, `disagreement_gate`, and `risk_gate`, fill:

| Route | Seed 42 clean MSE | Seed 42 mean fault MSE | Seed 42 worst fault MSE | Seed 43 clean MSE | Seed 43 mean fault MSE | Seed 43 worst fault MSE |
|---|---:|---:|---:|---:|---:|---:|
| Raw full | Pending | Pending | Pending | Pending | Pending | Pending |
| Target dropout | Pending | Pending | Pending | Pending | Pending | Pending |
| Neighbor only | Pending | Pending | Pending | Pending | Pending | Pending |
| Two branch | Pending | Pending | Pending | Pending | Pending | Pending |
| Two branch + dropout | Pending | Pending | Pending | Pending | Pending | Pending |
| Variance gate | Pending | Pending | Pending | Pending | Pending | Pending |
| Neighbor-disagreement gate | Pending | Pending | Pending | Pending | Pending | Pending |
| Learned risk gate | Pending | Pending | Pending | Pending | Pending | Pending |

## Full case table and interpretation

Include every predeclared fault, seed and route (MSE and speed MAE) or link to the machine-readable JSON with a readable per-fault table. Report every gate's normal and fault flag rate. Give the held-out-family mean/worst for ramp, spike, lag and partial stuck. Explicitly compare test with development and state any contradiction. Do not choose a new headline fault after seeing test scores.

## Boundary of the claim

This is one time holdout for one early-selected target under artificial, independently corrupted input windows. It cannot establish general causal self-healing, real failure detection, calibrated uncertainty or sub-2 ms inference. Include the [final-scope limitations](FYP_FINAL_SCOPE_DRAFT.md) and identify needed external replications as future work.
