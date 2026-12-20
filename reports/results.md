# Additional comparisons of alarm times and missed changes

See the [supplement guide](../supplements/README.md#reproduce-tables-2-to-4) for Figure 2 and Tables 2–4. The analyses below use the top-level scripts and the recorded policies.

## Using incident histories to choose a threshold rule

Results for held-out policies and for new incidents on known policies are in [Hopper](policy_adoption_Hopper.csv) and [Walker2d](policy_adoption_Walker2d.csv). Each row names the environment, transfer design, allowance, condition, decision rule and deadline. A blank paired delay denotes zero jointly detected streams. A blank adoption count denotes the union of the two alarms.

The [full reproduction command](reproduction.md#commands) rebuilds the donor-only decisions, paired crossing times, complete donor cost curves, per-policy tables, nominal first-alarm risks and hazards, secondary comparisons and deletion results under `paper/policy_adoption/`. The protocol and the 40 outer and 760 inner memberships are in `experiments/policy_adoption/`. Donor libraries overlap. Held-out targets and new incidents on known policies answer different questions.

## Excluding a checkpoint from the calibration maximum

Leave-one-checkpoint-out calibration (LOCO) omits the target checkpoint when calculating the maximum used to set its threshold. The scaling-only control removes that exclusion and refits the threshold at the same alarm caps. A loss at a deadline means the control has yet to detect a change that LOCO detected by then. The control can still detect the change later.

Run `bash scripts/02_reproduce.sh` from the repository root. Paths in the table start at `outputs/reproduction/`. The files identify Hopper as `D`, Walker2d as `E` and gradual gravity reduction during continued learning as `gradual_updating_down`. The 84 configurations reuse trajectories from the same 40 policies.

| Comparison | Where to look | What to check |
|---|---|---|
| Two-checkpoint example | `paper/deadlines/verification.json` | The two-checkpoint example, tied calibration maxima, strict detection, overlapping caps and boundary cases. |
| Results overview, 84 configurations | `paper/deadlines/window_summary.csv`, rows 20 and 80, and `paper/deadlines/verification.json` | At the end of the gravity ramp, 0 of 47 eligible configurations had any loss. At window 80, 15 of 80 did. Across all windows 42 had a loss at some deadline, of which 27 recovered every original detection by window 80. |
| Paired primary detections | `paper/deadlines/deadlines.csv` (source point and window) and `paper/deadlines/loss_occurrences.csv` | 54 unchanged sets, 15 gain-only, 14 loss-only and one mixed at window 80. The 17 loss occurrences involve 11 trajectories from four policies. |
| Geometric normalization and refitting in Hopper | `paper/deadlines/hopper_refits.csv` for `D:GLR:geometric:floor_halved:matched6`. For achieved alarms under both original fits, see `hopper_geometric.achieved` (L and S) in `paper/deadlines/verification.json`. | Original fit under exclusion detected 53/80. Removing exclusion at the original caps detected 62/80 with ten gains and one loss. Two frozen and one updating alarm were allowed. The fits achieved (2, 0) and (2, 1) respectively. Both (4, 2) and (5, 1) miss checkpoint 717, replicate 2. At (5, 2) all 53 earlier detections return. |
| Endpoint cap costs on the complete panel | `paper/deadlines/cap_increases.csv` | In seven single-cap cases the minimum increase was +1 four times, +2 twice and +4 once. The other eight cases have separate frozen and updating caps. Each row gives the original cap, minimum and increment for the recorded divisors. The selected geometric Hopper refits are also verified with rational enclosures for their divisors. |
| False alarms on separate unchanged runs | `paper/deadlines/nominal_summary.csv` and `paper/deadlines/nominal_decisions.csv` | Six configurations × two modes × two rules, each cell out of 80. In Walker2d at frozen/updating caps (2, 0), one frozen evaluation stream alarmed under exclusion and zero without it. The six pairs use disjoint fit and evaluation replicates from the same trained policies. |
| Sensitivity of Hopper alarms to perturbations | `paper/certificate/verification.json` and `paper/certificate/paired_results/loss_tolerance.json` | All 160 primary rule decisions persist through ±0.1% perturbations to processed maxima with refitting. The lost stream's original detection and revised miss both persist through 0.306849%. Its first crossing at 79 was measured on the unperturbed path. |

The full run checks the three linked summary tables against regenerated outputs. The cap table shows all 15 endpoint-loss configurations. [Hopper refits](paper_hopper_refits.csv) · [Endpoint cap increases](paper_cap_increases.csv) · [Nominal alarm counts](paper_nominal_summary.csv)

## Correction-removal controls

Select the source identifier below in [diagnostic_condition_summary.csv](diagnostic_condition_summary.csv), keep `condition = gradual_updating_down` and an empty `omitted_checkpoint`, and compare `control_type = loco` with `scaling_only`. Read achieved alarms from [diagnostic_operating_points.csv](diagnostic_operating_points.csv) using the same identifiers.

| Source point identifier | LOCO detections | Scaling-only detections | Gains / losses | Frozen / updating alarms, both rules |
|---|---:|---:|---:|---:|
| `D:cut_search:pooled:zero:matched6` | 17/80 | 55/80 | 38 / 0 | 0/80 / 0/80 |
| `D:cut_search:arithmetic:original_caps:matched6` | 73/80 | 72/80 | 0 / 1 | 0/80 / 2/80 |

The first row uses zero caps. The second uses frozen/updating caps 4/2 and matched six-stream arithmetic target divisors. Pooled calibration uses a divisor of one; a membership label does not mean six records were needed to estimate that constant.

For the adverse arithmetic example, restricted mean delay changes from 44.1125 to 44.65 monitoring windows; a miss receives 81. The lost primary stream is checkpoint 703, replicate 2.

Among the 84 full-panel scaling-only controls, 54 rows have both `gained = 0` and `lost = 0` for the primary condition. This means the primary detected sets are unchanged. It does not establish equality of delays, stable decisions, or deployment performance.

## Estimation memberships

[historical_operating_points.csv](historical_operating_points.csv) and [matched_operating_points.csv](matched_operating_points.csv) distinguish original target memberships from matched six-stream target estimation. [quantile_operating_points.csv](quantile_operating_points.csv) records the fixed 0.90-quantile normalizer with its own membership/family identifiers. Compare rows with compatible memberships and budgets.

## Figure preview

The [Walker2d diagnostic figure](../assets/checkpoint_diagnostics.png) shows a secondary comparison. Upper panels compare Walker2d arithmetic, geometric and quantile GLR at total cap two with eight-stream estimation. The lower panel shows paired arithmetic-to-quantile cut-search changes at matched six-stream target estimation and caps 4/1. It displays the five gains and four losses among 80 decisions. The other 71 decisions were unchanged.

## Interpretation limits

The caps limit alarm counts on the selected unchanged runs. They give no population guarantee. The comparisons share calibration data and involve retrospective choices. The additional unchanged streams in these diagnostics supply only maxima, so they support alarm counts but give no times of first crossing.

## Effect size and finite-input sensitivity

All 84 correction-removal controls are summarized by beta and tau with exact-rational threshold comparisons. In the Hopper pooled zero-cap example beta=tau=0.924175 (rounded): outside thresholds fall by 7.5825%, producing 38 primary gains. In the Hopper arithmetic 4/2-cap example beta=0.943710 and tau=1: inside thresholds rise by 5.9648%, with one primary loss. Walker2d arithmetic at total cap two has beta=0.962199 and tau=1; its inside threshold rises by 3.9286% while its primary detected set is unchanged.

For the five prescribed settings and paired full/omitted fits, all primary detected sets persist through magnitude 1e-4 in the 1,584 tested scenarios, although some tuning boundaries change at 1e-4. Larger perturbations change decisions. At magnitude 0.05, Hopper pooled correction-removal gains range from 0 to 44 with stable-only input changes and 0 to 39 with primary paths also perturbed, without losses. Arithmetic gains range from 0 to 2 and losses from 0 to 1 or 0 to 3, respectively. Walker2d quantile omission preserves its primary detected set in every tested scenario; available delays need not remain equal. These observations are finite-input sensitivity, not probabilities, confidence intervals, worst-case bounds or deployment guarantees. See [the protocol and reproduction instructions](reproduction.md#finite-input-sensitivity).
