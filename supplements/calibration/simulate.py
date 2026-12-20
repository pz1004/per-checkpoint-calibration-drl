"""Independent one-mode calibration study. Run with Python, numpy and numba."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from numba import njit

SEED = 20261220
REPS = 2000
TEST_N = 2048
TOL = 1.0e-11
LAWS = ("flat", "proportional", "saturating")
RATES = ("Reserved", "LCM", "U", "Wmm")
MEASURES = ("conflict", "delta", *RATES)
IDENT = ("law", "N", "k", "ceiling")
OUT = Path("synthetic")


@njit
def majorant(d, m, silent, x):
    """Least nondecreasing concave majorant on sorted distinct positive d."""
    u = np.zeros(len(d) + 1)
    v = np.zeros(len(d) + 1)
    n = 0
    for i in range(len(d)):
        if not silent[i] or m[i] <= v[n]:
            continue
        while n > 0 and (v[n] - v[n - 1]) * (d[i] - u[n]) <= (m[i] - v[n]) * (
            u[n] - u[n - 1]
        ):
            n -= 1
        n += 1
        u[n], v[n] = d[i], m[i]
    y = np.empty_like(x)
    pos = 0
    for i in range(len(x)):  # evaluation grid sorted
        while pos < n and x[i] >= u[pos + 1]:
            pos += 1
        if pos == n:
            y[i] = v[n]
        else:
            y[i] = v[pos] + (v[pos + 1] - v[pos]) * (x[i] - u[pos]) / (
                u[pos + 1] - u[pos]
            )
    return y


@njit
def envelope(d, m, k, x):
    """Single mode, no forced alarm, continuous peaks. Evaluate the rank envelope."""
    n = len(m)
    theta = np.sort(m / d)[n - 1 - k]
    b0 = np.sort(m)[n - 1 - k]
    f = np.minimum(b0, theta * x)
    # The rank is piecewise affine between pairwise slope intersections.
    # Only a tie at rank k+1 can change that affine piece. Including both sides
    # of a rank switch and the two endpoints suffices for minimization.
    for i in range(n):
        for j in range(i + 1, n):
            slope = (m[j] - m[i]) / (d[j] - d[i])
            if slope <= 0 or slope >= theta:
                continue
            intercept = m[i] - slope * d[i]
            if intercept <= 0:
                continue
            above = 0
            for index in range(n):
                if (
                    index != i
                    and index != j
                    and m[index] - slope * d[index] > intercept
                ):
                    above += 1
                    if above > k:
                        break
            if k - 1 <= above <= k:
                for r in range(len(f)):
                    f[r] = min(f[r], intercept + slope * x[r])
    return f


@njit
def fit(d, m, k, pooled, target):
    """Rows are Reserved, LCM, U, W_mm and F. Columns are donor then target."""
    n = len(m)
    x = np.concatenate((d, target))
    if np.any(np.diff(d) <= 0) or np.any(np.diff(target) < 0):
        raise ValueError(
            "Expected distinct increasing donor scales and ordered target scales"
        )
    ceiling = np.sort(m)[n - 1 - k] if pooled else np.max(m)
    keep = m <= ceiling
    free = k - np.count_nonzero(~keep)
    ratio = np.sort(m[keep] / d[keep])
    theta = ratio[len(ratio) - 1 - free]
    h = np.empty((5, len(x)))
    h[0] = np.minimum(ceiling, theta * x)
    res_silent = m <= h[0, :n] + TOL
    h[1, :n] = majorant(d, m, res_silent, d)
    h[1, n:] = majorant(d, m, res_silent, target)
    if free == 0:
        h[4] = h[1]
        gap = 0.0
    else:
        if not np.all(keep):
            raise ValueError(
                "Unexpected partial use of the cap in the two ceiling designs"
            )
        h[4] = envelope(d, m, k, x)
        gap = max(0.0, np.sort(m - h[4, :n])[n - 1 - k])
        gap = gap if gap > TOL else 0.0
    h[2] = np.minimum(ceiling, h[4] + gap)
    u_silent = m <= h[2, :n] + TOL
    if np.count_nonzero(~u_silent) != k:
        raise ValueError("U does not exhaust the cap. W_mm requires a separate check.")
    h[3, :n] = majorant(d, m, u_silent, d)
    h[3, n:] = majorant(d, m, u_silent, target)
    if (np.count_nonzero(m > h[4, :n] + TOL) > k) != (gap > 0):
        raise ValueError("Envelope conflict count and minimax gap disagree")
    if np.max(h[3] - h[2]) > TOL or np.max(h[1] - h[0]) > TOL:
        raise ValueError("Inconsistent majorant ordering")
    for j in range(4):
        if np.max(h[4] - h[j]) > TOL or np.max(h[j]) > ceiling + TOL:
            raise ValueError("Bounds on thresholds violated")
        if np.count_nonzero(m > h[j, :n] + TOL) != k:
            raise ValueError("Unexpected tuning count")
    return h, gap


def factor(d, law):
    if law == "flat":
        return np.ones_like(d)
    if law == "proportional":
        return d
    if law == "saturating":
        return np.minimum(d, 1.5)
    raise ValueError(law)


def run(out, reps, ntest):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for law_id, law in enumerate(LAWS):
        for n in (20, 60, 200):
            rng = np.random.Generator(np.random.PCG64([SEED, law_id, n]))
            results = {}
            for _ in range(reps):
                d = np.sort(rng.uniform(1.0, 2.0, size=n))
                m = factor(d, law) * rng.uniform(0.75, 1.25, size=n)
                target = np.sort(rng.uniform(1.0, 2.0, size=ntest))
                c = factor(target, law)
                for k in sorted({0, 1, n // 20}):
                    for pooled in (False, True):
                        h, gap = fit(d, m, k, pooled, target)
                        conditional = np.clip((1.25 - h[:4, n:] / c) / 0.5, 0.0, 1.0)
                        rates = conditional.mean(axis=1)
                        name = (law, n, k, "pooled" if pooled else "maximum")
                        results.setdefault(name, []).append(
                            [float(gap > 0), gap, *rates]
                        )
            for key, values in results.items():
                a = np.array(values)
                rows.append((key, a))
            print(law, n, reps, "samples completed", flush=True)
    with (out / "replicates.csv").open("x", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow((*IDENT, "replicate", *MEASURES))
        for key, values in rows:
            w.writerows([(*key, i, *row) for i, row in enumerate(values)])
    with (out / "summary.csv").open("x", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(
            (
                *IDENT,
                "samples",
                "test_scales",
                *MEASURES,
                *[field + "_se" for field in MEASURES],
                "LCM_minus_Reserved",
                "paired_se",
            )
        )
        for key, a in rows:
            diff = a[:, 3] - a[:, 2]
            w.writerow(
                (
                    *key,
                    reps,
                    ntest,
                    *a.mean(axis=0),
                    *(a.std(axis=0, ddof=1) / math.sqrt(reps)),
                    diff.mean(),
                    diff.std(ddof=1) / math.sqrt(reps),
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--reps", type=int, default=REPS)
    parser.add_argument("--test-scales", type=int, default=TEST_N)
    args = parser.parse_args()
    if args.reps < 2 or args.test_scales < 1:
        parser.error("At least two replicates and one target scale are required.")
    run(args.out, args.reps, args.test_scales)
