# CausalTSF-Repair v4: progress at the pause (24 December 2026)

Development only. No final test has been run for version 4.

## Design so far

1. **Forecasters:** trained on windows whose sensor levels and sizes are varied at random. The repair forecaster also has sensors hidden.
2. **Finder:** learns from normal data that we damage ourselves. It gives a probability to "nothing is wrong" and to each sensor.
3. **Repair rule:** hide the suspect and forecast again only when the finder is at least 90% sure.

The finder is trained on reversed and lost links, which are close to two of the test breaks. This must be stated with any result. The fault training baseline sees the same damage.

## Development results, seed 42 only (ETTh1 test period, already used by version 3)

Oil temperature error (MSE, lower is better). The constant average scores 1.97.

| Case | Version 3 repair | Version 4, no repair | Version 4 repair |
|---|---|---|---|
| Oil sensor lost, normal | 1.24 | 0.38 | 0.38 |
| Oil sensor lost, shortcut breaks | 3.59 | 5.25 | 3.94 |
| Oil sensor lost, other sensor faults | 2.46 | 0.50 | 0.57 |
| Oil sensor noisy, normal | 0.157 | 0.173 | 0.173 |
| Oil sensor noisy, shortcut breaks | 0.36 | 0.17 | 0.19 |

- Most of the gain comes from better forecaster training, not from repair.
- On shortcut breaks with the oil sensor lost, version 4 is still worse than version 3 and the constant average. The missed sign flip causes most of this.
- On ordinary sensor faults, repair makes the version 4 forecast slightly worse.

## To resume

1. Finish the development runs: seeds 100, 2024, 7 and 999 with `scripts/run_repair_v4.py`, without `--ot-bias` and with `--ot-bias 0.3`. Save to `runs/v4_dev/lost_SEED.json` and `noisy_SEED.json`. Each run took about 8 minutes with two at once.
2. Summarise with `scripts/summarise_repair_v4.py`.
3. Write and commit `docs/REPAIR_V4_PROTOCOL.md` before any final run.
4. Run the final test once: `--station station1 --period later` and `--station station2 --period test`. Neither period has been scored by any model so far.
5. Update the dashboard to version 4.
