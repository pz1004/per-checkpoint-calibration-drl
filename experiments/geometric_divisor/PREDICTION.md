# Geometric versus arithmetic normalization

## Design and timing

This summary records the predictions for an exploratory comparison on Hopper (Panel D) and Walker2d (Panel E). The choice of the geometric mean followed inspection of dispersion on the additional unchanged runs. The six predictions below were recorded before calculating thresholds, false alarms, detections or delays with that divisor. The same policies and score paths enter both comparisons.

For each checkpoint the baseline divisor `scale_full` is the arithmetic mean of eight unchanged peak scores. The alternative uses the geometric mean of the same eight scores. For positive peaks, the log of the geometric mean equals the mean of their logs. The reliability formula `m*rho/(m*rho + 1 - rho)`, where `rho` is the intraclass correlation of log peaks, describes the reliability of that mean on the log scale. The arithmetic mean on the original scale need not have the same reliability.

Any argument requiring a positive divisor independent of the calibration maxima still requires that independence after the substitution. With a single observation the two means coincide. Switching between them alone cannot establish a false-alarm guarantee for a divisor estimated on the calibration data.

## Observations available before the comparison

- The between-checkpoint standard deviation of held-out log maxima changed by `-6.7%` on Panel D and `-24.7%` on Panel E with geometric normalization. The corresponding changes were `+22.6%` and `+7.9%` for the arithmetic mean and `+22.6%` and `-10.4%` for the median.
- Across the twenty Panel D checkpoints, the standard deviation of the log divisor was `0.883` for the arithmetic mean and `0.748` for the geometric mean. The held-out target had standard deviation `0.631`. The respective correlations with that target were `0.519` and `0.647`.
- The recorded correlations for persistence of checkpoint scale were `0.716` and `0.664`.

These observations motivated the comparison. Dispersion was excluded from the six predictions.

## Measurements

Hold the score paths fixed and replace the divisor in the threshold calculation. Each panel has twenty checkpoints, 160 unchanged calibration streams, 160 additional unchanged streams and 320 changed streams. The additional streams supplied no data for the initial thresholds. The matched-budget comparison uses them to tune the multipliers, making those alarm counts retrospective.

Use the cached scores in `panel_{d,e}_baselines/scores`, the original maxima in `stage1_streams.csv` and the additional maxima in `experiments/stable_holdout`. The refitted scoring models reproduced all 320 original maxima to `1e-9`. Compare threshold levels, leave-one-replicate-out alarm counts, additional-stream alarm counts, detections and restricted delays. Repeat the paired sign test on mean restricted delays by checkpoint (P1) and the per-mode alarm count check (P2).

## Predictions

**G1 — the geometric divisor raises most thresholds.** The threshold for checkpoint `c` is `A_c * max_{c' != c} (max_j W_{c',j} / A_{c'})`, where `A` is the divisor and `W` denotes an unchanged peak. Replacing the arithmetic mean with the geometric mean can reduce the target divisor and increase the maximum of the other checkpoints' ratios. G1 predicts that the latter effect dominates for most checkpoints.

> On both panels, the geometric threshold exceeds the frozen normalized threshold for **at least
> 15 of 20** checkpoints in the changed-stream variant.

*Against:* thresholds falling at a majority of checkpoints.

**G2 — at a matched held-out false-alarm budget, it detects at least as well on Panel D.** Scale each rule's threshold to the same false-alarm budget on the 160 additional unchanged streams. Compare detections on the same changed streams.

> Panel D primary-condition detections under the geometric divisor are **at or above** the
> arithmetic rule's count at the same held-out budget.

*Against:* strictly fewer detections. This would show that lower between-checkpoint dispersion can coincide with worse detection at a matched budget.

**G3 — Walker2d detections remain limited.** The expected limitation arises before thresholding. The matched signal on Walker2d was smaller by a factor of 16 and the accumulated evidence from the generalized likelihood ratio (GLR) was smaller by a factor of 46.

> Panel E primary detections under the geometric divisor, at a matched held-out budget, remain
> **at or below 12 of 80**, compared with `24` for the ADWIN-style comparator.

*Against:* exceeding 12 detections. This would warrant examining how much the divisor contributes to missed changes on Walker2d.

**G4 — P1 would still have passed on Panel D.** Re-running the registered paired sign test on
per-checkpoint mean restricted delay, pooled minus geometric-normalized, across twenty
checkpoints.

> At least **15** positive differences and a one-sided exact sign-test `p < 0.05`.

*Against:* a failing sign test, which would mean the registered endpoint's success depended on
the arithmetic mean specifically.

**G5 — P2's registered caps would still have been met on Panel D.** In-sample stable false
alarms under the leave-one-replicate-out geometric divisor.

> At most `8` per policy mode of 80 — the registered literal cap — on Panel D.

*Against:* exceeding 8 in either mode, which would mean the geometric rule buys its fit with
specificity the registered protocol would have rejected.

**G6 — held-out specificity does not deteriorate.** Held-out false alarms under the full
eight-stream geometric divisor, scored on the 320 streams of `experiments/stable_holdout`.

> At or below the arithmetic rule's `3 of 160` (Panel D) and `2 of 160` (Panel E).

*Against:* a higher count in either panel. A higher threshold at most checkpoints could still leave more alarms at the remaining checkpoints.

## Interpretation

The comparison tests whether changing the divisor affects detection and false alarms on the recorded streams. Selection after inspection limits the evidence for generalization. Even a gain on both panels would require confirmation on new policies with the divisor fixed in advance. The original outcomes remain unchanged.
