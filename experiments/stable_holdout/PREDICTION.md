# Evaluation on additional unchanged streams

## Design and timing

This summary records predictions made before collecting and scoring additional unchanged streams. Replicates 4–7 use the same trained policies as replicates 0–3 with distinct environment seeds. Each panel initially used the same 160 streams for threshold calibration and false-alarm counts. The additional replicates evaluate the fixed thresholds without retuning. In separate exploratory comparisons, some configurations use those replicates for tuning.

The design uses **160 additional stable streams per panel** across replicates 4 through 7, both policy modes and twenty checkpoints in Panel D (Hopper-v5) and Panel E (Walker2d-v5).

- Reload policies from `model.zip` and, for updating streams, the associated `replay_buffer.pkl`.
- Refit each scoring model from its checkpoint's `stable_replay.parquet`. Require exact agreement with the cached Stage 1 scores before scoring a new stream.
- Retain the thresholds, scales and order statistic from `thresholds.json`.

Use the Stage 1 seed formula with new replicate indices 4–7. Panel D uses `30000 + seed*10 + replicate` and Panel E uses `20000 + seed*10 + replicate`. The new environment seeds are disjoint from the original seeds. Save the additional summaries separately in `experiments/stable_holdout/panel_{d,e}/`.

## Observations available when the predictions were made

The predictions drew on measurements from the original calibration streams and simulations based on them. ICC denotes the intraclass correlation and SD denotes the standard deviation.

- the one-way variance components of the log max statistic: ICC `0.125` on Panel D and `0.095`
  on Panel E, with bootstrap intervals over checkpoints covering zero;
- split-half scale persistence within the existing eight streams: log-scale Pearson
  `r = +0.39 (p=0.09)` on Panel D, `+0.22 (p=0.35)` on Panel E;
- that normalizing held-out-within-sample streams by a disjoint own-scale estimate *increases*
  between-checkpoint spread at a four-stream budget;
- from simulation at each panel's empirical shape, marginal false-alarm rates of `0.047` at a
  six-stream scale budget and `0.037` at eight.

These observations informed H1 through H4. Agreement on the additional streams would provide limited evidence of transfer within these same policies. The comparison in H5 had yet to be computed.

## Predictions

**H1 --- the eight-stream estimator is not worse than the six-stream one.** The changed-stream
rule divides by `scale_full`, an eight-stream mean that has never been evaluated on a null
stream; the reported stable counts come from a six-stream leave-one-replicate-out mean. Larger
budget means a less noisy divisor, so:

> Held-out stable false alarms under the frozen normalized rule with `scale_full` will be **at
> or below** the in-sample six-stream counts --- `6 of 80` on Panel D, `5 of 80` on Panel E ---
> and the held-out rate will lie in `[0.01, 0.09]` on both panels.

*Against:* a held-out count above 8 of 80 on either panel, or a rate outside that interval.

**H2 --- checkpoint scale persists weakly on Hopper and not measurably on Walker2d.** Correlate
each checkpoint's frozen eight-stream `scale_full` against the mean of its eight held-out
maxima, on the log scale, across twenty checkpoints.

> Panel D: Pearson `r` in `[0.20, 0.70]`, positive.
> Panel E: `r` below `0.45`, with a 95% interval containing zero.

*Against:* `r > 0.70` on either panel, which would mean the scale is far more persistent than
the split-half estimate implies and that normalization has a more persistent target than anticipated.

**H3 --- the calibrated statistic's ICC stays small.** One-way variance components of the log
max statistic on the 160 held-out streams.

> ICC in `[0.00, 0.30]` on both panels, with Panel D above Panel E.

*Against:* an ICC above 0.30 on either panel. This would indicate greater variation between checkpoints relative to variation within checkpoints than anticipated.

**H4 --- normalization does not reduce out-of-sample checkpoint spread much.** Between-checkpoint
SD of the log held-out maximum, raw against divided by the frozen `scale_full`.

> Panel D: reduction of less than 25%. Panel E: no reduction, or an increase.

*Against:* a reduction above 25% on Panel D or any material reduction on Panel E.

**H5 — the uniform-control comparison retains the same outcome on each panel.** Measure false alarms on the additional streams to set the budget for comparing rules on the same changed streams. Leave the fitted thresholds fixed.

> The frozen verdicts hold: the uniform control still fails on Panel D and still succeeds on
> Panel E.

*Against:* either verdict flipping, which would mean the frozen comparisons were decided by the
in-sample specificity budget rather than by the rules.

## Interpretation

The additional runs measure false alarms for fixed thresholds on fresh streams from the same policies. If H1 fails, the calibration counts alone provide a poor guide to false alarms on future unchanged streams. The comparison cannot establish a population false-alarm bound or performance for a checkpoint selected for deployment. The initial results that informed H2 through H4 limit the strength of any corroboration.
