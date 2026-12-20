"""Replay Table 4 draws for matched-alarm Reserved and nested list calibration.

Run after certified.py. --trace and --out are relative to the working directory.
All CSV rates and threshold ratios are fractions. Mixtures are integrated exactly.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from certified import (
    CANDIDATES,
    MULTIPLIER,
    PROCEDURES,
    TRACE,
    ceiling,
    check,
    cutoff,
    policies,
    rank,
    training_list,
)
from simulate import LAWS, REPS, SEED, TEST_N, TOL, factor, fit


def rates(h, c):
    """Average the conditional crossing probabilities over common target scales."""
    t = h / c
    alarm = np.clip(2.5 - 2 * t, 0, 1).mean(axis=-1)
    hit = np.clip(2.5 - 2 * t / MULTIPLIER, 0, 1).mean(axis=-1)
    return np.stack((alarm, hit), axis=-1)


def first_allowed(misses, order):
    idx = np.flatnonzero(misses.sum(axis=1) <= misses.shape[1] - order)
    return idx[0] + 1 if len(idx) else np.inf


def capped(z, order, cap, target):
    theta = cutoff(z, order)
    return np.minimum(cap, theta * target) if np.isfinite(theta) else None


def candidate(idx, test):
    if np.isfinite(idx):
        return CANDIDATES[int(idx) - 1], test[int(idx) - 1]
    return "Abstain", None


def replay(rows, law_id, n):
    """Recreate the original draws, checking recorded decisions on every draw."""
    law = LAWS[law_id]
    rng = np.random.Generator(np.random.PCG64([SEED, law_id, n]))
    train_rng = np.random.Generator(np.random.PCG64([SEED, law_id, n, 1]))
    cap, k = ceiling(law), n // 20
    j = rank(n, 1)
    # Search for a bracket in this range. Fail if the target falls outside it.
    allowances = np.arange(k, n // 8 + 1)
    grid = np.empty((REPS, len(allowances), 2))
    draws = []
    for i in range(REPS):
        train_d, train_m = policies(train_rng, law, n)
        d, m = policies(rng, law, n)
        target = np.sort(rng.uniform(1.0, 2.0, size=TEST_N))
        c = factor(target, law)
        h = fit(d, m, k, False, target)[0][:4, n:]
        slopes = np.sort(m / d)[n - 1 - allowances]
        reserved = np.minimum(m.max(), slopes[:, None] * target)
        check(np.allclose(reserved[0], h[0], atol=TOL, rtol=0), "Reserved mismatch")
        check(
            np.array_equal((m > slopes[:, None] * d + TOL).sum(1), allowances),
            "Reserved tuning counts",
        )
        grid[i] = rates(reserved, c)
        # Order first covering indices, including one extra infinity. With a
        # nested list, counting exceedances for each candidate gives the same q.
        cal, test = training_list(train_d, train_m, cap, d, target)
        check(
            np.all(np.diff(cal, axis=0) >= -TOL)
            and np.all(np.diff(test, axis=0) >= -TOL),
            "List order",
        )
        misses = m > cal
        check(np.all(misses[:-1] >= misses[1:]), "Nested coverage")
        index = misses.sum(axis=0)
        index = np.where(index == len(CANDIDATES), np.inf, index + 1)
        q = cutoff(index, j)
        forced = int((m > cap).sum())

        check(q == first_allowed(misses, j), "Nested index rank vs exceedance count")
        check(np.isfinite(q) == (forced <= n - j), "Nested issuance")
        z = np.where(m > cap, np.inf, m / d)
        reference = capped(z, n - k, cap, target)
        ranked = capped(z, j, cap, target)
        split_idx = first_allowed(misses, rank(n, len(CANDIDATES)))
        split_name, split = candidate(split_idx, test)
        name, nested = candidate(q, test)
        check((ranked is None) == (nested is None), "Rank and Nested issuance")
        for method, threshold in zip(
            PROCEDURES, (*h, reference, ranked, split), strict=True
        ):
            src = next(rows)
            check(
                (src["law"], int(src["N"]), int(src["replicate"]), src["procedure"])
                == (law, n, i, method),
                "Original trace order",
            )
            fixed = method in ("FixedReserved", "Rank", "Split")
            check(
                int(src["forced"]) == (forced if fixed else 0)
                and abs(float(src["ceiling"]) - (cap if fixed else m.max())) < TOL,
                "Original ceiling or forced count",
            )
            choice = split_name if method == "Split" else method
            if threshold is None:
                choice = "Abstain"
                expected = np.zeros(2)
                check(not src["threshold_ratio"], "Level on abstention")
            else:
                expected = rates(threshold, c)
                level = np.mean(threshold / (reference if fixed else h[0]))
                check(
                    abs(float(src["threshold_ratio"]) - level) <= TOL, "Original level"
                )
            check(src["choice"] == choice, "Original candidate")
            observed = np.array(
                [float(src["joint_alarm"]), float(src["joint_detection"])]
            )
            check(np.max(np.abs(observed - expected)) <= TOL, "Original rate")
        alarm, hit = rates(nested, c) if nested is not None else (0.0, 0.0)
        w_a, w_h = rates(h[3], c)
        u_a, u_h = rates(h[2], c)
        draws.append(
            dict(
                law=law,
                N=n,
                replicate=i,
                forced=forced,
                nested_choice=name,
                joint_alarm=alarm,
                joint_detection=hit,
                threshold_ratio="" if nested is None else np.mean(nested / reference),
                Wmm_alarm=w_a,
                Wmm_hit=w_h,
                U_alarm=u_a,
                U_hit=u_h,
                Reserved_alarm=grid[i, 0, 0],
                Reserved_hit=grid[i, 0, 1],
                U_above=np.mean(h[2] / c > 1.25),
                Reserved_above=np.mean(h[0] / c > 1.25),
                U_below=np.mean(h[2] / c < 0.90),
                Reserved_below=np.mean(h[0] / c < 0.90),
                Wmm_outside=np.mean((h[3] / c > 1.25) | (h[3] / c < 0.90)),
            )
        )
    return draws, allowances, grid


def nested_summary(draws):
    n = draws[0]["N"]
    choice = np.array([r["nested_choice"] for r in draws])
    issued = choice != "Abstain"
    alarms = np.array([r["joint_alarm"] for r in draws])
    hits = np.array([r["joint_detection"] for r in draws])
    levels = np.array(
        [r["threshold_ratio"] for r in draws if r["threshold_ratio"] != ""]
    )
    check(len(levels) == issued.sum() > 1, "Level denominator")
    result = dict(
        law=draws[0]["law"],
        N=n,
        samples=REPS,
        test_scales=TEST_N,
        order_index=rank(n, 1),
        issued=issued.sum(),
        abstained=(~issued).sum(),
    )
    for name in CANDIDATES:
        result["chosen_" + name] = (choice == name).sum()
    for key, values in dict(
        abstention=1.0 - issued,
        joint_alarm=alarms,
        joint_detection=hits,
        issued_alarm=alarms[issued],
        issued_detection=hits[issued],
        threshold_ratio=levels,
    ).items():
        result[key] = values.mean()
        result[key + "_se"] = values.std(ddof=1) / math.sqrt(len(values))
    return result


def matched_summary(draws, allowances, grid):
    """Post hoc match on the mean alarm probability, separately by law and N."""
    target = np.array([[r["Wmm_alarm"], r["Wmm_hit"]] for r in draws])
    check(np.all(np.diff(grid[:, :, 0], axis=1) >= -TOL), "Nonmonotone alarm rates")

    # Row 0 is the full sample. Remaining rows omit one independent replicate,
    # re-estimating both the alarm target and the mixing probability each time.
    def means(x):
        return np.concatenate(
            (x.mean(axis=0, keepdims=True), (x.sum(axis=0) - x) / (REPS - 1))
        )

    g, t = means(grid), means(target)
    hi = int(np.searchsorted(g[0, :, 0], t[0, 0]))
    check(0 < hi < len(allowances), "No bracket for mean alarm probability")
    lo = hi - 1
    # Strict inequalities also verify that every deletion has the same bracket.
    check(np.all((g[:, lo, 0] < t[:, 0]) & (t[:, 0] < g[:, hi, 0])), "Unstable bracket")
    weight = (t[:, 0] - g[:, lo, 0]) / (g[:, hi, 0] - g[:, lo, 0])
    mixed = g[:, lo] + weight[:, None] * (g[:, hi] - g[:, lo])
    check(np.max(np.abs(mixed[:, 0] - t[:, 0])) <= TOL, "Alarm match failed")
    gap = t[:, 1] - mixed[:, 1]

    def se(x):
        return (REPS - 1) * x[1:].std(ddof=1) / math.sqrt(REPS)

    n = draws[0]["N"]
    r = dict(
        law=draws[0]["law"],
        N=n,
        samples=REPS,
        test_scales=TEST_N,
        k_lo=allowances[lo],
        k_hi=allowances[hi],
        prob_hi=weight[0],
        prob_hi_se=se(weight),
        mean_allowance=(allowances[lo] + weight[0]) / n,
        lo_alarm=g[0, lo, 0],
        lo_hit=g[0, lo, 1],
        hi_alarm=g[0, hi, 0],
        hi_hit=g[0, hi, 1],
        matched_alarm=mixed[0, 0],
        matched_alarm_se=se(mixed[:, 0]),
        matched_hit=mixed[0, 1],
        matched_hit_se=se(mixed[:, 1]),
        Wmm_minus_matched=gap[0],
        Wmm_minus_matched_se=se(gap),
    )
    for key in (
        "Wmm_alarm",
        "Wmm_hit",
        "U_alarm",
        "U_hit",
        "Reserved_alarm",
        "Reserved_hit",
        "U_above",
        "Reserved_above",
        "U_below",
        "Reserved_below",
        "Wmm_outside",
    ):
        r[key] = np.mean([d[key] for d in draws])
    for i, row in enumerate(draws):
        row.update(
            k_lo=allowances[lo],
            k_hi=allowances[hi],
            lo_alarm=grid[i, lo, 0],
            lo_hit=grid[i, lo, 1],
            hi_alarm=grid[i, hi, 0],
            hi_hit=grid[i, hi, 1],
        )
    return r


def run(trace, out):
    out.mkdir(parents=True, exist_ok=False)
    nested, matched, all_draws = [], [], []
    with trace.open(newline="") as file:
        rows = csv.DictReader(file)
        check(tuple(rows.fieldnames) == TRACE, "Unexpected trace header")
        for law_id, law in enumerate(LAWS):
            for n in (60, 200):
                draws, allowances, grid = replay(rows, law_id, n)
                nested.append(nested_summary(draws))
                matched.append(matched_summary(draws, allowances, grid))
                all_draws.extend(draws)
                print(law, n, REPS, "paired draws verified", flush=True)
        check(next(rows, None) is None, "Unexpected additional rows")
    for name, data in [
        ("nested", nested),
        ("matched", matched),
        ("replicates", all_draws),
    ]:
        with (out / (name + ".csv")).open("x", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=Path("certified/replicates.csv"))
    parser.add_argument("--out", type=Path, default=Path("comparisons"))
    args = parser.parse_args()
    run(args.trace, args.out)
