# Additional checks on recorded scores

For the threshold comparisons in Figure 2 and Tables 2–4, use the [supplement guide](../supplements/README.md#reproduce-tables-2-to-4). The [top-level scripts](../scripts/) run additional checks on the same policy libraries. They measure how threshold normalization, changes in the calibration set and the choice of deadline affect individual alarms.

The [Hopper](policy_adoption_Hopper.csv) and [Walker2d](policy_adoption_Walker2d.csv) summaries compare decisions on held-out policies and on new incidents from known policies. Each task includes five strategies, two allowances and four change conditions.

- [Results and scientific identifiers](results.md)
- [Installation, stages and output interpretation](reproduction.md)
- [Frozen input and output hashes](reproduction_manifest.json)
- [Verification of the 23 November 2026 processed inputs](verification.json)
- [Endpoint cap increases, all 15 configurations](paper_cap_increases.csv)
- [Hopper cap refits](paper_hopper_refits.csv)
- [False alarms in six fits on separate unchanged runs](paper_nominal_summary.csv)
- [Original operating points](historical_operating_points.csv)
- [Matched-membership operating points](matched_operating_points.csv)
- [Quantile operating points](quantile_operating_points.csv)
- [Diagnostic operating points and achieved alarms](diagnostic_operating_points.csv)
- [Diagnostic condition-level counts, delays, gains and losses](diagnostic_condition_summary.csv)

The full run compares the summary tables with their regenerated counterparts. Use the [reproduction manifest](reproduction_manifest.json) for the current file names and hashes. The dated [verification record](verification.json) documents a software export of 138 files. Its file counts, version and raw-data references apply only to that export. The current commands run on the processed scores included here.

The [additional-stream protocol](../experiments/stable_holdout/PREDICTION.md) and the [geometric normalization protocol](../experiments/geometric_divisor/PREDICTION.md) record the evidence available when each comparison was specified. The added streams came from the same trained policies. Observations on those streams motivated geometric normalization, so the comparison is exploratory.
