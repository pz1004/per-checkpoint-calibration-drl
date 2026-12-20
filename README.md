# Which missed changes can threshold recalibration recover under false-alarm constraints?

**Sooyoung Jang, Sungpil Woo and Ahyun Lee**

A reinforcement learning monitor can detect more changes overall and still lose an existing warning. We ask which misses a new threshold can recover by a given deadline while preserving each warning on the same scores. We consider nondecreasing concave curves with separate false-alarm budgets for fixed policies and policies that continue learning.

[Reproduce Figure 2 and Tables 2–4](supplements/README.md#reproduce-tables-2-to-4) with the [calibration programs](supplements/calibration/). They classify incidents, compare threshold rules and evaluate false alarms, detection and abstention on simulated policies.

[GitHub repository](https://github.com/pz1004/per-checkpoint-calibration-drl) · [Instructions for all three archives](supplements/README.md) · [Checksums](supplements/SHA256SUMS)

## Choose an analysis

| Archive | What you can reproduce |
| --- | --- |
| **[compatibility-archive.zip](supplements/compatibility-archive.zip)** | The main study of 20 Hopper and 20 Walker2d policies, including threshold comparisons, alarm times and the sensitivity analysis at the next higher tuning peak. |
| [seed-results.zip](supplements/seed-results.zip) | How the results changed when varying the random seeds for the features and the predictor separately. |
| [pilot-replay.zip](supplements/pilot-replay.zip) | The four-environment pilot and the decision to stop before testing recalibration on independent policy libraries. |

The main archive contains all the recorded scores needed for the primary results. You can run the analysis on a CPU without training policies or downloading raw simulation data.

## Run the main threshold comparisons

Copy or download [compatibility-archive.zip](supplements/compatibility-archive.zip) and [SHA256SUMS](supplements/SHA256SUMS) into an empty directory. Run the following commands there. The reference environment used Linux x86-64 and CPython 3.11.8.

```bash
sha256sum --check --ignore-missing SHA256SUMS
unzip -q compatibility-archive.zip
cd compatibility-archive
sha256sum --check SHA256SUMS
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B replay.py --output results
```

Use the `requirements.txt` inside `compatibility-archive/`. It pins NumPy 1.26.4. The [seed analysis](supplements/README.md#run-the-analyses) uses the repository's root `requirements.txt` in a separate environment.

The replay refits the thresholds and checks all **131 output files** against `expected.json` before saving them in `results/`. A successful run prints `Verified 131 files` followed by the output path. Choose a new output directory for each run. To reduce CPU use, add `--workers 1` to the replay command.

### Where to find the results

| Question | Files in `results/` |
| --- | --- |
| Can one curve attain every policy’s lowest feasible threshold? | `envelope_fits.csv` and `ceiling_panels.csv` |
| Which incidents were detected, delayed or missed after recalibration? | `comparison.csv`, `predictions.csv` and `shape_predictions.csv` |
| Which misses were recoverable at the next higher tuning peak? | `interior_panels.csv` |

## Interpreting the comparisons

The main comparison protects the largest tuning peak while relaxing the allowance from zero to 5% per mode. At the baseline score, the highest optimal curve detected 70 of 80 gradual gravity reductions with updating in Hopper. The lowest optimal curve detected 74 and raised five false alarms in 80 unchanged updating runs, compared with four for the highest. Of the 70 incidents both curves detected, the lower curve gave earlier warnings in 57 across 17 policies. It recovered four misses on two other policies. Earlier warnings saved 201 waiting windows and recoveries saved 24.

[The incident analysis](supplements/calibration/partitions.py) includes gradual and abrupt reductions in both policy modes for Hopper and Walker2d. The nine score settings reuse the primary incidents. The [ceiling comparison](supplements/calibration/conservative.py) checks the maximum and the first peak above the pooled constant separately.

The [paired comparison](supplements/calibration/policy_comparison.py) checks the same 80 incidents under both ceilings. The least concave majorant under the lowest feasible constant detected the same 74 changes with identical false alarms and saved four more windows. The certificate explains why advancing those four warnings required a larger worst-case threshold gap under the original ceiling. [Figure 2](supplements/calibration/hopper_figure.py) traces the four detection cases for Hopper policy 712.

The [simulation](supplements/calibration/certified.py) and its [paired comparisons](supplements/calibration/comparisons.py) separate the empirical tuning allowance from the false-alarm probability on new policies. At matched average alarm rates, the lowest optimum and a capped proportional rule differed by less than 0.015 percentage points in detection across the six simulated settings. For exchangeable policies, the rank guarantee covers the joint event of issuing a rule and raising a false alarm. [Reproduction notes](supplements/README.md#reading-the-comparisons) explain the matching calculation, abstention and conditional outcomes.

## Additional checks and data coverage

The top-level [scripts](scripts/) use processed data to check how recalibration affects alarm times and missed detections. See the [results](reports/results.md) and [reproduction instructions](reports/reproduction.md) for these checks.

The downloads include the processed scores needed to reproduce these comparisons. Reconstructing the scores from raw trajectories would also require the original simulation records, policy checkpoints, replay buffers and detector files. Those raw inputs are outside this repository.

## License

Original project code is licensed under the [MIT License](LICENSE), copyright
2026 Sooyoung Jang, Sungpil Woo, and Ahyun Lee.

The WATCH-derived module, `src/rl/socis/watch.py`, retains the upstream
BSD-3-Clause terms. See [Third-party notices](THIRD_PARTY_NOTICES.md) for its
copyright, pinned source revision, and complete license text.

## Acknowledgement

This work was supported in part by the National Research Foundation of Korea (grant RS-2026-25602117, funded by the Korean government through the Ministry of Science and ICT) and Hanbat National University (2026 research fund).
