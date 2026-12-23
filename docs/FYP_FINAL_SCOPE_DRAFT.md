# Defensible FYP scope after the bounded experiments

This is a **draft research scope**, not a claim that the dissertation is complete. The bounded final time-holdout test is now complete. This draft reflects the user's preference to deliver a credible project with explicit limitations and future work rather than imply that every element of the original framework has been proven.

## Research question that the evidence can answer

**How do simple sensor-reliability controls and the proposed latent repair components behave when a forecasting model encounters controlled sensor faults, and which conditions make live repair difficult?**

The original project aimed to prevent, detect and surgically repair shortcuts under distribution shift. The current implementation tests pieces of that idea but does not validate the complete blueprint. The strongest defensible contribution is an **empirical, reproducible robustness and failure analysis**:

1. Demonstrate how a target-history shortcut can fail while graph-neighbor information remains predictive in a defined PEMS-BAY task.
2. Compare full-input, target-channel dropout, always-neighbor, heuristic gates, a two-branch target/neighbor route, and one learned reliability gate under fixed faults and splits. Report clean error and each fault's absolute and relative error, rather than only one favorable shift.
3. Diagnose why the original representation and intervention hypotheses have not met their stronger claims: PICA can remove useful signal, `Z_e` can contain predictive information, directly decoding it can damage clean forecasts, and a projected or gated route can lose to simple controls.
4. Provide reproducible scripts, source hashes, fixed protocols, Colab training, two seeds and a [one-time final time-holdout confirmation](PEMS_BAY_FINAL_TEST_RESULT.md).

This is a substantial final-year **evaluation contribution** even if the proposed repair algorithm does not win. It is **not** evidence that causal factors were identified or that the system self-heals generally.

## Claims supported within the selected target and time holdout

- The selected PEMS-BAY target has a measured dependence on its own history and useful information in six neighbors. Artificial corruption of target history can raise forecast error substantially.
- Whole-target-channel dropout and always-neighbor forecasting are strong robustness baselines. The two-branch fusion route failed its predeclared fault advantage rule on two-seed later validation.
- A full-window stuck fault is too easy for a simple variance detector; a broader fixed suite shows that the same detector and neighbor-disagreement gate miss several value faults.
- A single learned risk gate trained on selected early-validation fault families failed all predeclared transfer screens in both seeds. Its failure is a result to explain, not a reason to retune on later validation.
- The original latent projector and decoder analyses reveal information-preservation and transfer problems; the original weight-repair operation in the slides is not implemented or validated.

The [frozen time holdout](PEMS_BAY_FINAL_TEST_RESULT.md) confirms the same broad ranking for this selected target: always-neighbor has the best equal-weight mean and worst fault MSE in both seeds, while full-input has lower normal error and can fail badly under corruption. The two-branch and learned gates do not establish an advantage over the strong simple controls. This is **within-task time confirmation**, not external sensor, dataset or natural-fault generalization.

## Important limitations and future work

| Current limit | What it means | Future work |
|---|---|---|
| One early-selected PEMS-BAY target for the neural fault study | Results do not represent all 325 sensors or every network condition | Preselect more targets from training data, train matched models and repeat across datasets |
| Window-level artificial faults | Adjacent forecast windows can imply inconsistent fault states; no natural device-failure labels | Use continuous event-level injection and field-recorded failures |
| Two neural seeds | Variation is visible but uncertainty estimates remain limited | More seeds, confidence intervals and independent target replications |
| Saved local MLP/ridge controls | Not a faithful official SRAF-ID, FOIL, LatentTSF or SensorFault-Bench comparison | Reproduce or integrate selected published baselines under matched inputs and tuning budgets |
| No successful latent intervention or live general fault detector | Cannot claim causal self-healing, shortcut nullification or weight patching | A new method with a justified causal assumption and disjoint fault-family/time evaluation |
| No validated uncertainty or streaming latency claim | The original calibration, CRPS and 2 ms promises remain unsupported | Observation-space predictive distribution, synchronized GPU timing and event-level latency |

Related work must acknowledge that [SRAF-ID](https://www.mdpi.com/1424-8220/26/16/5263) already studies temporal/neighbor repair on METR-LA and PEMS-BAY, and [SensorFault-Bench](https://github.com/awindmann/SensorFault-Bench) already defines multi-fault robustness and transfer reporting. The FYP's value here is the transparent comparison and negative mechanism evidence under its **own** stated scope, not priority over those methods.

## Final confirmation and report work still required

1. **Completed:** the final-test script and table template were committed before opening the 20% PEMS-BAY test period. The [one-time result](PEMS_BAY_FINAL_TEST_RESULT.md) reports the selected target, every fixed case, all saved routes and gates, mean/worst error and routing rates without post-test selection.
2. **Still required:** align the dissertation and slides with the implemented method and measured outcomes. Put the original ambitious blueprint in a proposed/future-work section rather than presenting it as completed. Include the negative results and limitations above.
3. **For a broader empirical claim:** preselect more targets/datasets without consulting their outcomes, obtain field-fault evidence if possible, and compare matched published methods. These extensions are future work rather than a reason to change the finished one-target test.

The bounded empirical evaluation is now complete for one selected target. No additional Colab training is needed to document it. If the intended degree assessment instead requires a *positive new algorithm*, that is a separate research cycle; current evidence does not support claiming one.
