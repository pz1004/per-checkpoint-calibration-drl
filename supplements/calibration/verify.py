"""Check results by enumerating feasible alarm sets and all pairwise slope events."""

import csv
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from simulate import IDENT, LAWS, MEASURES, REPS, TEST_N, factor, fit

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("synthetic")


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


def compare(a, b, label):
    if not np.allclose(a, b, atol=3e-10, rtol=1e-11):
        raise RuntimeError((label, a, b))


def direct_majorant(d, m, x):
    # Supremum of all admissible chord heights and horizontal extensions.
    points = [(0.0, 0.0), *zip(d, m, strict=True)]
    y = np.zeros(len(x))
    for i, (d2, m2) in enumerate(points):
        y = np.maximum(y, np.where(x >= d2, m2, 0.0))
        for d1, m1 in points[:i]:
            chord = m1 + (m2 - m1) * (x - d1) / (d2 - d1)
            y = np.maximum(y, np.where((x >= d1) & (x <= d2), chord, 0.0))
    return y


def direct_check(d, m, k, pooled, target):
    x = np.r_[d, target]
    n = len(d)
    L = sorted(m, reverse=True)[k if pooled else 0]
    candidates = []
    ratios = []
    for silent in combinations(range(n), n - k):
        z = list(silent)
        if max(m[z]) <= L:
            candidates.append(direct_majorant(d[z], m[z], x))
            ratios.append(max(m[z] / d[z]))
    candidates = np.asarray(candidates)
    f = candidates.min(axis=0)
    # A polygonal curve's excess over concave F is convex on each segment.
    # The origins agree and tails are horizontal after the final donor.
    gaps = np.max((candidates - f)[:, :n], axis=1)
    gap = np.min(gaps)
    w = candidates[gaps < gap + 1.0e-11].min(axis=0)
    u = np.minimum(L, f + gap)
    reserved = np.minimum(L, min(ratios) * x)
    silent = m <= reserved[:n] + 1.0e-11
    lcm = direct_majorant(d[silent], m[silent], x)
    h, estimated = fit(d, m, k, pooled, target)
    compare(
        h, np.stack([reserved, lcm, u, w, f]), "independent feasible set calculation"
    )
    compare(estimated, gap, "independent additive excess")


def full_check(d, m, k, target):
    # Exhaustive slopes without any rank filtering or early exits.
    x = np.r_[d, target]
    n = len(d)
    i, j = np.triu_indices(n, 1)
    slopes = np.r_[0.0, m / d, (m[j] - m[i]) / (d[j] - d[i])]
    slopes = slopes[slopes >= 0]
    f = np.full_like(x, max(m))
    for s in np.array_split(slopes, max(1, len(slopes) // 256)):
        intercepts = np.sort(m[None, :] - s[:, None] * d[None, :], axis=1)[
            :, -k - 1
        ].clip(min=0.0)
        f = np.minimum(f, np.min(intercepts[:, None] + s[:, None] * x[None, :], axis=0))
    h, unused = fit(d, m, k, False, target)
    compare(h[4], f, "full slope scan")


def check_solvers():
    rng = np.random.default_rng(928365)
    target = np.linspace(0.0, 3.0, 31)
    nchecked = 0
    for n in (4, 6, 8):
        for law in LAWS:
            for _ in range(10):
                d = np.sort(rng.uniform(1, 2, n))
                m = factor(d, law) * rng.uniform(0.75, 1.25, n)
                for k in (0, 1, 2):
                    for pooled in (False, True):
                        direct_check(d, m, k, pooled, target)
                        nchecked += 1
    print("Independent feasible-set and chord enumeration cases", nchecked)
    nchecked = 0
    for n in (20, 60, 200):
        for law in LAWS:
            for _ in range(3):
                d = np.sort(rng.uniform(1, 2, n))
                m = factor(d, law) * rng.uniform(0.75, 1.25, n)
                for k in sorted({0, 1, n // 20}):
                    full_check(d, m, k, target)
                    nchecked += 1
    print("Full slope-rank comparisons", nchecked)


def check_outputs():
    with (ROOT / "summary.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    expected = {
        (law, str(n), str(k), ceiling)
        for law in LAWS
        for n in (20, 60, 200)
        for k in {0, 1, n // 20}
        for ceiling in ("maximum", "pooled")
    }

    def key(row):
        return tuple(row[j] for j in IDENT)

    check(
        len(rows) == len(expected) and {key(row) for row in rows} == expected,
        "summary keys",
    )
    traces = {id_: [] for id_ in expected}
    with (ROOT / "replicates.csv").open() as fp:
        for row in csv.DictReader(fp):
            block = traces[key(row)]
            check(int(row["replicate"]) == len(block), "replicate index")
            block.append([float(row[f]) for f in MEASURES])
    for row in rows:
        check(
            int(row["test_scales"]) == TEST_N and int(row["samples"]) == REPS,
            "sample settings",
        )
        a = np.asarray(traces[key(row)])
        check(a.shape == (REPS, len(MEASURES)), "replicate shape")
        check(
            np.array_equal(a[:, 0], (a[:, 1] > 0).astype(float)), "conflict and excess"
        )
        check(np.all((a[:, 2:] >= 0) & (a[:, 2:] <= 1)), "alarm bounds")
        check(
            np.all(a[:, 3] >= a[:, 2] - 1.0e-10)
            and np.all(a[:, 5] >= a[:, 4] - 1.0e-10),
            "alarm order",
        )
        if row["ceiling"] == "pooled" or row["k"] == "0":
            check(np.all(a[:, :2] == 0), "mandatory majorant conflict")
            compare(a[:, 3], a[:, 4], "LCM vs U")
            compare(a[:, 4], a[:, 5], "W vs U")
        compare(
            a.mean(axis=0), [float(row[field]) for field in MEASURES], "summary means"
        )
        compare(
            a.std(axis=0, ddof=1) / np.sqrt(REPS),
            [float(row[field + "_se"]) for field in MEASURES],
            "summary SE",
        )
        diff = a[:, 3] - a[:, 2]
        compare(np.mean(diff), float(row["LCM_minus_Reserved"]), "paired mean")
        compare(
            np.std(diff, ddof=1) / np.sqrt(REPS), float(row["paired_se"]), "paired SE"
        )
    print(
        "Aggregate cells",
        len(rows),
        "paired fit records",
        len(rows) * REPS,
        "donor samples",
        REPS * 3 * len(LAWS),
    )
    print("Maximum Monte Carlo standard errors")
    for field in MEASURES:
        print(field, max(float(row[field + "_se"]) for row in rows))


if __name__ == "__main__":
    check_solvers()
    check_outputs()
