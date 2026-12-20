# Reproduce the additional numerical checks

The commands below evaluate policy transfer, normalization and the effect of threshold changes on individual detections. For Figure 2 and Tables 2–4, use the [supplement guide](../supplements/README.md#reproduce-tables-2-to-4).

Use Python 3.11 and `python -m pip install -r requirements.txt` from the repository root. NumPy 2.3.2, pandas 2.3.1, SciPy 1.16.1 and PyYAML 6.0.2 match the original lock. Python's standard library supplies hashing and exact fractions.

## Commands

```bash
bash scripts/01_example.sh
bash scripts/02_reproduce.sh
```

The scripts use `python` from the activated environment. `PYTHON=/path/to/python` selects another interpreter. An optional first argument selects a fresh output directory, for example `bash scripts/02_reproduce.sh outputs/run-02`. Existing output directories are rejected and retained.

The minimal example copies only the diagnostic engine and example into an isolated worktree. It checks eight points and 216 decisions; full-panel detections are 5/12 for LOCO and 7/12 for scaling-only, with zero stable alarms. No paths are supplied, so delays are unavailable. This is a deterministic software example, not an additional experiment.

## Full processed-input run

The runner verifies the declared code and input files against [reproduction_manifest.json](reproduction_manifest.json), copies them into `<output>/worktree/`, and executes the analysis there. The runner enables assertion checks for the analysis scripts that use them. All required inputs are included in the repository.

| Stage | Exact regenerated outputs | Independent checks |
|---|---:|---|
| Original cached-path analysis | 12 CSVs | Membership, calibration, historical regression |
| Matched membership and threshold diagnostics | 28 CSVs | Arithmetic, stopping times, adverse inputs |
| Quantile diagnostics | 19 CSVs | Independent formulas and adverse cases |
| Reusable diagnostic inputs | 8 files | Source identities and exact serialized tables |
| Correction removal and checkpoint omission | 10 CSVs | Independent decisions, membership coverage, worked cases |
| Exact-rational propagation audit | 9 files | Rational fixtures and interpretation checks |
| Effect sizes and finite-input sensitivity | 14 files | 84 controls, 1,584 scenarios, 25,344 fits and 5,968,512 independently replayed decisions |
| Deadline analysis and nominal evaluation | `paper/deadlines/` | All 6,720 configuration–window pairs, exact minima for recorded divisors, geometric-root enclosures for the selected Hopper refits, and all 24 cells of the nominal evaluation |
| Geometric Hopper certificate | `paper/certificate/` | Rational root and margin enclosures, 160 primary rule decisions at ±0.1%, and the paired bound for the lost stream |
| Policy transfer | `paper/policy_adoption/` | Two transfer designs, five strategies, two allowances, four change conditions and omission of each policy in turn |

The runner checks the name, size and SHA-256 digest of each of the 134 expected outputs in ten groups. It also checks the ten summary tables under `reports/` against the regenerated files. The [result index](results.md) identifies the individual streams and refits for the detection comparisons.

After running both numbered commands, `python scripts/check_failure_cases.py` changes a toy threshold, a displayed cap increase and the reported Hopper tolerance in temporary copies. Each check must fail for the specific numerical discrepancy under ordinary and optimized Python.

A successful run writes `summary.json` with counts, elapsed seconds and package versions. Subprocess logs are in `logs/` and intermediate tables are in `worktree/`. The [dated verification record](verification.json) covers nine output groups before inclusion of policy transfer. Those groups took 585.59 seconds and occupied about 1.4 GB on the reference machine. Allow additional space for the policy transfer results and Python environment.

Some lower-level scripts resolve sibling result paths in their own experiment tree. Use the public runner to create those dependencies in order; afterwards, commands from the [diagnostic interface](../experiments/revision_20260930_r4/DIAGNOSTIC_INTERFACE.md) can be applied from that generated worktree.

## Data coverage

These commands start from recorded scores. They reproduce the numerical comparisons without policy training, raw simulation trajectories or detector reconstruction. The input records and summaries are included in the repository. The larger output tables are generated locally. The checks establish reproducibility on the recorded data. Performance on independently trained policy libraries remains untested.

## Finite-input sensitivity

The frozen [protocol](../experiments/revision_20260930_r4/sensitivity_protocol.json) specifies magnitudes 0, 1e-6, 1e-4, 1e-3, 1e-2 and 0.05. It uses 32 deterministic single-stream vectors and 100 PCG64 vectors with seed 20261006, reused across magnitudes, input scopes, families, controls and full/omitted fits. Factors multiply complete available statistic paths; the frozen additional-stable inputs contain maxima only, so this sensitivity analysis leaves their delays unavailable. Divisors, calibration maxima and stable-only selectors are recomputed. No raw scoring, training, simulation or detector fitting is performed.

After the full runner has constructed its processed tables, the standalone commands from that worktree are:

```bash
python experiments/revision_20260930_r4/review_analysis.py \
  --inputs experiments/revision_20260930_r4/diagnostic_inputs \
  --reference experiments/revision_20260930_r4/numerical_reference \
  --protocol experiments/revision_20260930_r4/sensitivity_protocol.json \
  --output outputs/fresh-review
python experiments/revision_20260930_r4/review_check.py \
  --inputs experiments/revision_20260930_r4/diagnostic_inputs \
  --reference experiments/revision_20260930_r4/numerical_reference \
  --protocol experiments/revision_20260930_r4/sensitivity_protocol.json \
  --results outputs/fresh-review --report outputs/fresh-review-check.json
```

`effects.csv` and `effect_intervals.csv.gz` contain exact beta/tau values, threshold changes and strict interval membership for all 84 controls. `vectors.csv.gz` and `factors.csv.gz` retain every shared factor; `divisors.csv.gz` contains formula outputs. `fits.csv` records complete donor and tuning-boundary ties and changes from zero input. `decisions.csv.gz` contains paired primary/tuning records with available delays and signed, absolute and relative crossing margins. `paired.csv` separates correction removal from omission and reports gains, losses and changed delays on identical IDs. `persistence.csv` gives descriptive scenario counts. The zero gate checks every selected historical threshold, donor, boundary, decision and available delay before nonzero scenarios run.

The checker independently replays all scenarios with scalar order statistics, checks all 84 summaries against exact-rational records, and tests strict endpoint equality, within/across-checkpoint ties, unchanged sets, simultaneous gains/losses, fixed-cap deletion monotonicity and invalid inputs. NumPy/pandas versions must match `requirements.txt`; unpinned arithmetic can fail the zero gate.

These are finite-input sensitivity results. Scenario counts are not probabilities, confidence intervals or worst-case guarantees. All scenarios preserve memberships and caps; the omitted fits retain 152 tuning and 76 primary records.
