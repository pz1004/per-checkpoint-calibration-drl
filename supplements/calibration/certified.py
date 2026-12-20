"""Paired incident and certification simulation for Table 4. Run beside simulate.py."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from simulate import LAWS, RATES, REPS, SEED, TEST_N, TOL, factor, fit, majorant

MULTIPLIER = 1.2
FIXED = ("FixedReserved", "Rank", "Split")
PROCEDURES = (*RATES, *FIXED)
CANDIDATES = ("LCM", "Reserved", "Constant")
TRACE = (
    "law",
    "N",
    "replicate",
    "procedure",
    "ceiling",
    "forced",
    "choice",
    "joint_alarm",
    "joint_detection",
    "threshold_ratio",
)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def ceiling(law):
    """The population 98th percentile fixed before drawing any policies."""
    if law == "flat":
        return 1.24
    # For r = 2 or 1.5 integrate P(min(D,r)*Z > t) over D on [1,2].
    # In the upper tail this gives 5 - 4t/r - 2t log(1.25r/t).
    r = {"proportional": 2.0, "saturating": 1.5}[law]
    lo, hi = 1.25, 1.25 * r
    for _ in range(60):
        t = (lo + hi) / 2
        if 5 - 4 * t / r - 2 * t * math.log(1.25 * r / t) > 0.02:
            lo = t
        else:
            hi = t
    return hi


def rank(n, candidates):
    """One-based ceil((n + 1) * (1 - 0.05 / candidates)), using integer arithmetic."""
    return n + 1 - (n + 1) // (20 * candidates)


def cutoff(scores, j):
    return np.sort(np.append(scores, math.inf))[j - 1]


def training_list(training_d, training_m, cap, calibration_d, target):
    """Fit at the training maximum. Clip all three candidates at the fixed cap."""
    n = len(training_d)
    theta = cutoff(training_m / training_d, n - n // 20)
    silent = training_m <= theta * training_d + TOL
    check(np.count_nonzero(~silent) == n // 20, "Training budget")
    limit = min(np.max(training_m), cap)

    def curves(x):
        lcm = majorant(training_d, training_m, silent, x)
        return np.stack(
            (
                np.minimum(lcm, cap),
                np.minimum(limit, theta * x),
                np.full_like(x, cap),
            )
        )

    return curves(calibration_d), curves(target)


def policies(rng, law, n):
    d = np.sort(rng.uniform(1.0, 2.0, size=n))
    return d, factor(d, law) * rng.uniform(0.75, 1.25, size=n)


def trials(law_id, n):
    law = LAWS[law_id]
    k = n // 20
    cap = ceiling(law)
    # Unchanged calibration and test streams from simulate.py. Split training
    # uses an additional independent generator with a separate seed sequence.
    paired = np.random.Generator(np.random.PCG64([SEED, law_id, n]))
    training = np.random.Generator(np.random.PCG64([SEED, law_id, n, 1]))
    j_rank = rank(n, 1)
    j_split = rank(n, len(CANDIDATES))
    for i in range(REPS):
        train_d, train_m = policies(training, law, n)
        d, m = policies(paired, law, n)
        target = np.sort(paired.uniform(1.0, 2.0, size=TEST_N))
        c = factor(target, law)
        empirical = fit(d, m, k, False, target)[0][:4, n:]
        # Proposition 2 and the comparison at 5% empirical budget, both at cap.
        forced = int(np.count_nonzero(m > cap))
        z = np.where(m > cap, np.inf, m / d)
        theta_ref = cutoff(z, n - k)
        reference = None
        if np.isfinite(theta_ref):
            reference = np.minimum(cap, theta_ref * target)
            count = np.count_nonzero(m > np.minimum(cap, theta_ref * d) + TOL)
            check(count == k, "Fixed Reserved calibration count")
        theta = cutoff(z, j_rank)
        ranked = None
        if np.isfinite(theta):
            ranked = np.minimum(cap, theta * target)
            count = np.count_nonzero(m > np.minimum(cap, theta * d) + TOL)
            check(count == n - j_rank, "Rank calibration count")
            check(np.all(ranked >= reference), "Rank threshold below reference")
        # The fixed priority order uses only residual ranks and no refitting.
        calibration_h, target_h = training_list(train_d, train_m, cap, d, target)
        selected = None
        chosen = "Abstain"
        for name, h, ht in zip(CANDIDATES, calibration_h, target_h, strict=True):
            if cutoff(m - h, j_split) <= 0:
                chosen, selected = name, ht
                break
        # All candidates are capped and the highest is constant at the cap.
        for h, j in [(reference, n - k), (ranked, j_rank), (selected, j_split)]:
            check((h is None) == (forced > n - j), "Issuance count mismatch")
            if h is not None:
                check(forced <= k and np.all(h <= cap), "Fixed cap feasibility")
        names = (
            *RATES,
            "FixedReserved" if reference is not None else "Abstain",
            "Rank" if ranked is not None else "Abstain",
            chosen,
        )
        heights = (*empirical, reference, ranked, selected)
        for method, choice, h in zip(PROCEDURES, names, heights, strict=True):
            fixed = method in FIXED
            limit = cap if fixed else m.max()
            if h is None:
                alarm, detection, ratio = 0.0, 0.0, ""
            else:
                # Integrate Z out analytically on a shared set of new scales.
                alarm = np.clip((1.25 - h / c) / 0.5, 0.0, 1.0).mean()
                detection = np.clip(
                    (1.25 - h / (MULTIPLIER * c)) / 0.5, 0.0, 1.0
                ).mean()
                ratio = (h / (reference if fixed else empirical[0])).mean()
                check(0 <= alarm <= detection <= 1 and ratio > 0, "Invalid rate")
            yield (
                law,
                n,
                i,
                method,
                limit,
                forced if fixed else 0,
                choice,
                alarm,
                detection,
                ratio,
            )


def summarize(block):
    law, n, _, method = block[0][:4]
    fixed = method in FIXED
    j = (
        rank(n, 1 if method == "Rank" else 3)
        if method in ("Rank", "Split")
        else n - n // 20
    )
    issued = np.array([row[6] != "Abstain" for row in block])
    alarms = np.array([row[7] for row in block])
    detections = np.array([row[8] for row in block])
    ratios = np.array([row[9] for row in block if row[9] != ""])
    check(len(block) == REPS and len(ratios) == issued.sum() > 1, "Wrong denominators")
    result = dict(
        law=law,
        N=n,
        procedure=method,
        samples=REPS,
        test_scales=TEST_N,
        fixed_L=ceiling(law) if fixed else "",
        order_index=j,
        issued=issued.sum(),
        abstained=REPS - issued.sum(),
    )
    for name in CANDIDATES:
        result["split_" + name] = (
            sum(row[6] == name for row in block) if method == "Split" else ""
        )
    metrics = dict(
        abstention=1.0 - issued,
        joint_alarm=alarms,
        joint_detection=detections,
        issued_alarm=alarms[issued],
        issued_detection=detections[issued],
        threshold_ratio=ratios,
    )
    for key, values in metrics.items():
        result[key] = values.mean()
        result[key + "_se"] = values.std(ddof=1) / math.sqrt(len(values))
    if fixed:
        theoretical = sum(
            math.comb(n, b) * 0.02**b * 0.98 ** (n - b) for b in range(n - j + 1, n + 1)
        )
        result["exact_abstention"] = theoretical
        se = math.sqrt(theoretical * (1 - theoretical) / REPS)
        check(abs(theoretical - result["abstention"]) < 6 * se, "Binomial tail check")
    else:
        result["exact_abstention"] = 0.0
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    results = []
    with (out / "replicates.csv").open("x", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(TRACE)
        for law_id, law in enumerate(LAWS):
            for n in (60, 200):
                blocks = {name: [] for name in PROCEDURES}
                for row in trials(law_id, n):
                    writer.writerow(row)
                    blocks[row[3]].append(row)
                results.extend(summarize(block) for block in blocks.values())
                print(law, n, REPS, "paired samples completed", flush=True)
    with (out / "summary.csv").open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("certified"))
    run(parser.parse_args().out)
