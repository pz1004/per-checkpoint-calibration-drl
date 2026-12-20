"""Compare ceilings on the same Hopper paths and describe nominal peak variation.

Run beside baselines.py, sensitivity.py and partitions.py with e.g.
python -B policy_comparison.py compatibility-archive.zip --out policy
"""

import argparse
import csv
from fractions import Fraction as Q
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from baselines import PREFIX, check, load
from partitions import thresholds
from scipy.stats import spearmanr
from sensitivity import ceilings, fit, scales, tuning

RULES = ("Lmax", "U_Lmax", "Wmm_Lmax", "B0", "Reserved_B0", "LCM_B0")


def hopper(ar, paths):
    """Fit on reference means and donor tuning peaks, then pair the test paths."""
    from level_drop import records
    from monitor import cross

    pop = ar.POPS["Hopper"]
    peaks = {k: Q(v[-1]) for k, v in paths.items() if k[1] in ar.MODES and k[2] < 4}
    d = scales(ar, peaks, pop, ar.ROLES["scale"])
    for target in pop:
        groups = tuning(ar, peaks, pop, target)
        levels = ceilings(groups)
        donors = records(paths, [s for s in pop if s != target])
        check(donors == [[(d[s], v) for s, v in g] for g in groups], "donor records")
        conflict, h = thresholds(donors, d[target])
        floor, gap, lcm, reserved = fit(d, groups, levels["B0"], target)
        check(
            conflict
            and h["incumbent"] == levels["Lmax"]
            and h["pooled"] == levels["B0"]
            and gap == 0
            and floor[target] == lcm,
            "ceiling or conflict mismatch",
        )
        heights = dict(
            zip(
                RULES,
                (h["incumbent"], h["U"], h["W"], h["pooled"], reserved, lcm),
                strict=True,
            )
        )
        for c in (ar.MAIN, *ar.MODES):
            role = "new_incident_test" if c == ar.MAIN else "nominal_test"
            for r in ar.ROLES[role]:
                path = paths[target, c, r]
                times = {k: cross(path, v) for k, v in heights.items()}
                for k, v in heights.items():
                    first = next((t for t, y in enumerate(path, 1) if Q(y) > v), 81)
                    check(times[k] == first, "strict crossing mismatch")
                yield dict(target=target, condition=c, rep=r, **times)


def summarize(ar, rows):
    groups = {c: [r for r in rows if r["condition"] == c] for c in (ar.MAIN, *ar.MODES)}
    check(
        len(rows) == len({(r["target"], r["condition"], r["rep"]) for r in rows}) == 240
        and all(len(g) == 80 for g in groups.values()),
        "path inventory",
    )
    inc = groups[ar.MAIN]
    for rule in RULES:
        shared = [r for r in inc if max(r[rule], r["U_Lmax"]) <= 80]
        out = dict(
            rule=rule,
            hits20=sum(r[rule] <= 20 for r in inc),
            hits80=sum(r[rule] <= 80 for r in inc),
            frozen=sum(r[rule] <= 80 for r in groups[ar.MODES[0]]),
            updating=sum(r[rule] <= 80 for r in groups[ar.MODES[1]]),
            wait=sum(r[rule] - 1 for r in inc),
            common_U=len(shared),
            earlier_common_U=sum(r[rule] < r["U_Lmax"] for r in shared),
            later_common_U=sum(r[rule] > r["U_Lmax"] for r in shared),
            gained_U=sum(r[rule] <= 80 < r["U_Lmax"] for r in inc),
            lost_U=sum(r["U_Lmax"] <= 80 < r[rule] for r in inc),
        )
        for other in ("Lmax", "B0", "U_Lmax", "Wmm_Lmax"):
            diff = [r[other] - r[rule] for r in inc]
            out["saved_vs_" + other] = sum(diff)
            out["shorter_vs_" + other] = sum(t > 0 for t in diff)
            out["longer_vs_" + other] = sum(t < 0 for t in diff)
        yield out
    # Same incident and alarm identities, not just the same totals.
    for r in rows:
        w = r["Wmm_Lmax"]
        check(
            (w <= 80) == (r["Reserved_B0"] <= 80) == (r["LCM_B0"] <= 80),
            "endpoint mismatch",
        )
        if r["condition"] == ar.MAIN:
            check(w - r["LCM_B0"] == int(r["target"] == 706), "LCM timing difference")
        else:
            check(w == r["Reserved_B0"] == r["LCM_B0"], "nominal timing difference")


def timing(ar, rows):
    """Resample intact Hopper targets, re-counting shared hits in each draw."""
    by_path = {(r["target"], r["rep"]): r for r in rows if r["condition"] == ar.MAIN}
    policies = ar.POPS["Hopper"]
    reps = ar.ROLES["new_incident_test"]
    u, w = (
        np.array([[by_path[s, r][key] for r in reps] for s in policies])
        for key in ("U_Lmax", "Wmm_Lmax")
    )
    check(u.shape == (20, 4) and np.all(w <= u), "paired incident paths")
    draws = np.random.default_rng(20261128).multinomial(
        20, np.full(20, 1 / 20), size=10000
    )
    shared = (w <= 80) & (u <= 80)
    delta = u - w
    for name, gain, include in (
        ("earlier_fraction_shared", w < u, shared),
        ("windows_saved_per_shared", delta, shared),
        ("windows_saved_per_incident", delta, np.ones_like(shared)),
    ):
        sums = (gain * include).sum(axis=1)
        counts = include.sum(axis=1)
        denominator = draws @ counts
        check(np.all(denominator > 0), "empty resample")
        values = (draws @ sums) / denominator
        low, high = np.percentile(values, [2.5, 97.5])
        if name == "windows_saved_per_incident":
            check(
                (sums.sum(), counts.sum(), low, high) == (225, 80, 1.925, 3.9125),
                "overall waiting-time sensitivity",
            )
        yield dict(
            measure=name,
            numerator=sums.sum(),
            denominator=counts.sum(),
            estimate=sums.sum() / counts.sum(),
            low=low,
            high=high,
            draws=len(draws),
            minimum_count=denominator.min(),
            maximum_count=denominator.max(),
        )


def variation(x):
    """Between/total sums of squares and one-way moment estimates.

    Rows are policies. Columns are replicates. ICCs use the working assumption
    of independent, exchangeable repeats within policy. They remain descriptive
    because each reload shares generator states. Keep negative values unchanged.
    """
    n, k = x.shape
    avg = x.mean(axis=1, keepdims=True)
    between = k * np.square(avg - x.mean()).sum()
    within = np.square(x - avg).sum()
    total = np.square(x - x.mean()).sum()
    check(
        n == 20 and k in (2, 4) and between > 0 and np.isclose(between + within, total),
        "variance decomposition",
    )
    b = between / (n - 1)
    w = within / (n * (k - 1))
    return dict(
        ss_between=between,
        ss_total=total,
        fraction=between / total,
        icc_single=(b - w) / (b + (k - 1) * w),
        icc_mean=1 - w / b,
    )


def nominal_peaks(ar, data, paths, pop, role, baseline):
    reps = ar.ROLES[role]
    out = np.array(
        [[[ar.prefix(data[s, c, r])[-1] for r in reps] for c in ar.MODES] for s in pop]
    )
    if baseline:
        saved = [[[paths[s, c, r][-1] for r in reps] for c in ar.MODES] for s in pop]
        check(np.array_equal(out, saved), "baseline nominal peaks")
    return out


def nominal(ar, archive, paths):
    """Rescore the same nominal runs. Replicates 2 and 3 are excluded throughout."""
    with ZipFile(archive) as z:
        legacy = ar.read_zip(z.read(PREFIX + "inputs/legacy.zip"), PREFIX)
        seed = ar.read_zip(z.read(PREFIX + "inputs/seed-results.zip"))
    scores, _ = ar.scores(legacy, seed)
    rows, means = [], []
    for name, data in scores.items():
        for env, pop in ar.POPS.items():
            ref, test = (
                nominal_peaks(ar, data, paths, pop, role, name == "baseline")
                for role in ("scale", "nominal_test")
            )
            check(
                ref.shape == (20, 2, 2) and test.shape == (20, 2, 4),
                "nominal inventory",
            )
            # Pool the two modes equally in each split. Also keep their separate
            # summaries and the two matched replicate means for sensitivity.
            paired = ref.mean(axis=1)
            a, b = paired.mean(axis=1), test.mean(axis=(1, 2))
            context = dict(environment=env, setting=name)
            for j, s in enumerate(pop):
                means.append(
                    dict(
                        **context,
                        policy=s,
                        pair0=paired[j, 0],
                        pair1=paired[j, 1],
                        mean_reference=a[j],
                        mean_evaluation=b[j],
                    )
                )
            rank = spearmanr(a, b).statistic
            check(np.isfinite(rank), "invalid rank correlation")
            row = dict(
                **context,
                n_policies=len(pop),
                peaks=ref.size,
                spearman_reference_evaluation=rank,
            )
            for label, x in (
                ("peaks", ref.reshape(20, 4)),
                ("frozen", ref[:, 0]),
                ("updating", ref[:, 1]),
                ("pair", paired),
            ):
                row.update({label + "_" + k: v for k, v in variation(x).items()})
            # Permute the second frozen/updating pair intact across policies.
            # Centering each replicate separately gives S_between = sum_s
            # (z_s0 + z_s1)^2. The mean cross-term under permutation is zero.
            z = paired - paired.mean(axis=0)
            expected = np.square(z).sum()
            # Every pair of indices occurs once across these cyclic shifts.
            cyclic = [
                np.square(z[:, 0] + np.roll(z[:, 1], k)).sum() for k in range(len(pop))
            ]
            check(
                np.isclose(cyclic[0], row["peaks_ss_between"])
                and np.isclose(np.mean(cyclic), expected),
                "pairing identity",
            )
            row["random_pairing_fraction"] = expected / row["peaks_ss_total"]
            rows.append(row)
    check(len(rows) == 18 and len(means) == 360, "missing settings")
    return rows, means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("policy"))
    args = parser.parse_args()
    check(not args.out.exists(), "choose a new output directory")
    ar, paths = load(args.archive)
    rows = list(hopper(ar, paths))
    summary = list(summarize(ar, rows))
    ranges = list(timing(ar, rows))
    shares, means = nominal(ar, args.archive, paths)
    args.out.mkdir(parents=True)
    for name, values in (
        ("crossings", rows),
        ("summary", summary),
        ("timing", ranges),
        ("variation", shares),
        ("means", means),
    ):
        with (args.out / (name + ".csv")).open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=values[0], lineterminator="\n")
            w.writeheader()
            w.writerows(values)
    print(f"Verified {len(rows)} Hopper paths and {len(shares)} nominal panels.")


if __name__ == "__main__":
    main()
