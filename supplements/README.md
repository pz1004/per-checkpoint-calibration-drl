# Which missed changes can threshold recalibration recover under false-alarm constraints?

The three archives contain code and processed data for the paper. The [calibration programs](calibration/) evaluate missed changes by deadline, compare alternative thresholds and simulate detection and abstention. All analyses run on a CPU.

| Download | Contents | Where to start after extraction |
| --- | --- | --- |
| [compatibility-archive.zip](compatibility-archive.zip) | Main study in Hopper and Walker2d. Includes policy assignments, monitoring paths, threshold comparisons, numerical checks and plotting code. | Open the README in `compatibility-archive/`. The replay checks 131 numerical output files. |
| [seed-results.zip](seed-results.zip) | Sensitivity to random-feature and predictor seeds for the 40 policies. The two sweeps share the baseline. | Open the README in `seed-results/` to regenerate and compare six CSV files. |
| [pilot-replay.zip](pilot-replay.zip) | Exploratory pilot using 1,760 recorded streams from 40 policies across four environments. | Open the top-level README in `pilot-replay/` to reproduce the eligibility decision, table and figure. |

The main archive already includes the seed inputs it needs. Download the separate seed package to reproduce the two seed summaries independently. The pilot replay reports which environments met the eligibility criteria for independent testing.

## Verify and extract

Place the three archives and [SHA256SUMS](SHA256SUMS) in the same directory. Run these commands there on Linux. The main archive creates its own folder. The other two need separate destinations.

~~~bash
sha256sum -c SHA256SUMS
unzip -q compatibility-archive.zip
unzip -q seed-results.zip -d seed-results
unzip -q pilot-replay.zip -d pilot-replay
~~~

For a single download, compare the output of `sha256sum filename.zip` with that archive's entry in the checksum file. Each extracted directory also contains a manifest for checking individual files.

## Run the analyses

Use separate Python 3.11 environments. The main analysis pins NumPy 1.26.4 and the seed analysis uses NumPy 2.3.2. Start each procedure in its extracted folder, use a new output directory and follow the bundled README for verification.

- **Main analysis** — Install the extracted `requirements.txt` and run `python -B replay.py --output results --workers 4`. Use `--workers 1` for a single worker.
- **Seed summaries** — Install the [repository requirements](../requirements.txt) in a separate environment. Follow the bundled README to prepare the `regenerated` directory, run both summaries and compare them with the archived CSVs.
- **Pilot** — Run `uv run --project source --frozen --no-dev python -B replay.py results`. The final PDF comparison depends on the recorded plotting environment and fonts.

For additional checks of alarm times and missed detections using the repository's top-level scripts, see the [reproduction instructions](../reports/reproduction.md).

## Reproduce Tables 2 to 4

These commands also reproduce Figure 2. Run from the repository root on Linux with Python 3.11. The commands create an isolated environment and a fresh output directory. Run them in Bash and stop if any check fails. The synthetic study can run separately with just NumPy and Numba.

~~~bash
set -e
project="$PWD"
inputs="$project/supplements"
code="$inputs/calibration"
work=$(mktemp -d)
echo "$work"
(cd "$inputs" && sha256sum --check --ignore-missing SHA256SUMS)
cd "$work"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.16.3 numba==0.63.1
unzip -q "$inputs/compatibility-archive.zip"
(cd compatibility-archive && sha256sum --check --quiet SHA256SUMS)
mkdir ceiling
(cd ceiling && python -B "$code/conservative.py" ../compatibility-archive)
python -B "$code/baselines.py" "$inputs/compatibility-archive.zip" baselines
python -B "$code/simulate.py"
python -B "$code/verify.py"
mkdir partitions
(cd partitions && python -B "$code/partitions.py" ../compatibility-archive)
python -B "$code/sensitivity.py" "$inputs/compatibility-archive.zip" sensitivity
python -B "$code/certified.py"
python -B "$code/comparisons.py"
python -B "$code/policy_comparison.py" "$inputs/compatibility-archive.zip" --out policy
python -m pip install -r compatibility-archive/requirements-figures.txt
python -B "$code/hopper_figure.py" compatibility-archive --out hopper-figure
sha256sum --check "$code/expected.sha256"
~~~

| Paper | Output | Interpretation |
| --- | --- | --- |
| Table 2 | `partitions/summary.csv`, `partitions/paths.csv` | Select `scores=baseline` and `subset=all` in the summary. Each incident condition has 80 runs per task. The four categories at each deadline are `every`, `some`, `larger_gap` and `infeasible`. A first crossing of 81 means a miss. |
| Policy sensitivity | `partitions/omissions.csv`, `partitions/bootstrap.csv` | Drop or resample whole targets, keeping the fitted rules fixed. In the summary, `scores=nine` and `subset=conflicts` reuse the primary incidents across settings. |
| Ceiling sensitivity | `ceiling/ceilings.csv`, `ceiling/times.csv` | In the times file, `maximum=1` selects the largest tuning peak. `first=1` selects the first peak above the pooled constant. The flags can coincide. |
| Figure 2 | `hopper-figure/Fig-hopper.pdf`, `tuning.csv`, `curves.csv`, `incident.csv` in the same directory | Plot 76 tuning peaks, both ceiling choices and the running peak of policy 712, replicate 3. The CSV covers all 80 monitoring windows. |
| Table 3 | `partitions/paths.csv`, `baselines/times.csv`, `baselines/folds.csv` | Use the baseline score. The first group uses the maximum ceiling. The second uses the pooled constant. Sum crossing window minus one, assigning 81 to misses. |
| Paired results and nominal peaks | `policy/summary.csv`, `policy/crossings.csv`, `policy/timing.csv`, `policy/variation.csv`, `policy/means.csv` | Compare the same Hopper runs under both ceilings, check the shared detections, and compare the between-policy share of peak variance against random replicate pairing. |
| Shape and scale | `sensitivity/walker.csv`, `sensitivity/perturbations.csv` | Compare the individually attainable monotone and concave thresholds and check the scale bound against each refit. |
| Table 4 | `certified/summary.csv`, `certified/replicates.csv` | Panel A uses the largest calibration peak. Panel B uses a fixed population percentile. Each law and sample size has 2,000 draws, each with 2,048 new scales. The incident multiplies a nominal peak by 1.2. |
| Matched and Nested in Table 4 | `comparisons/matched.csv`, `comparisons/nested.csv`, `comparisons/replicates.csv` | Replay the 12,000 paired draws after checking the seven original methods against the 84,000 recorded rows. |
| Additional budgets | `synthetic/summary.csv`, `synthetic/replicates.csv` | The 48 settings vary the law, sample size, allowance and ceiling. The same calibration samples and target scales are used across settings within a law and sample size. |

### Reading the comparisons

For the primary Hopper comparison, filter the Hopper rows in `partitions/paths.csv` to the baseline setting and the condition `gradual_updating_down`. The columns `U` and `W` give crossing windows for the highest and lowest optimal curves. A miss has value 81.

- At `deadline=80`, the `earlier` field in the partition summaries counts all reductions in assigned time, including recovered misses. Of 61 reductions, 57 were earlier shared detections (`W < U <= 80`) and four were recoveries (`W <= 80` and `U = 81`). Counting distinct targets separately gives 17 and two policies, respectively. The corresponding sums of `U - W` are 201 and 24 windows.
- For the nine settings, use all Hopper rows with `conflict=1` for the same condition. Of 449 reductions in assigned time, 429 were earlier shared detections and 20 were recoveries. The 640 evaluations reuse 80 incident runs.
- At 5% prevalence and zero waiting cost, the break-even miss penalty equals 19 times the number of added updating alarms divided by the number of recoveries. For each omitted target, use the `some` counts for `stable_updating` and `gradual_updating_down` in the Hopper rows of `partitions/omissions.csv` with `scores=baseline` and `subset=all`. Omitting either 710 or 717 raises the penalty from 4.75 to 9.50 false alarms. Omitting 712 lowers it to zero. The other 17 omissions leave it unchanged.

The Table 4 CSV files store probabilities as fractions. Multiply by 100 to obtain percentages. Joint rates include all calibration draws and count an event only if a rule was issued and the peak exceeded its threshold. Conditional rates and mean threshold ratios use issued draws only. The denominator for each ratio is the empirical Reserved threshold at the same scale and ceiling. Split and Nested share an extra independent training sample of size `N`. For the fixed ceiling, `FixedReserved` abstains if the empirical budget is infeasible.

Panel A matches the mean new-policy alarm rate of the lowest optimum by interpolating between adjacent integer budgets for Reserved. The mean allowance is the expected count divided by the calibration size. One weight per law and size uses all nominal test probabilities. The match is retrospective and leaves the original 5% comparisons intact.

In Panel B, Rank and Nested issued on exactly the same draws. Nested ranked the first curve covering each calibration peak in the ordered list used by Split. With 200 calibration policies, Nested allows nine peaks above the fixed ceiling and Split allows two. The exact binomial abstention probabilities are 0.75% and 76.49%, respectively. On issued draws, Nested gave both lower alarm rates and lower detection rates than Rank in all six settings.

The checksums cover 27 numerical outputs in the reference environment. The programs also check attainable thresholds and compare abstention frequencies with exact binomial tails. Use a fresh output directory for each replay.
