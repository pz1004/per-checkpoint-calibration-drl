"""Compare nominal-only baselines on the original held-out score paths."""

import argparse
import csv
import hashlib
import sys
from fractions import Fraction as Q
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog

SHA = "b2718e087ee32f64c1c1d48ec9f20cfbf69431c0772a6ec35e8d2df91a9649ed"
PREFIX = "compatibility-archive/"


def check(test, message):
    if not test:
        raise ValueError(message)


def load(archive):
    """Use the verified archive's path reader and existing benchmark functions."""
    check(hashlib.sha256(archive.read_bytes()).hexdigest() == SHA, "source changed")
    sys.path.insert(0, str(archive.resolve()) + "/" + PREFIX)
    import archive_data as ar

    with ZipFile(archive) as z:
        legacy = ar.read_zip(z.read(PREFIX + "inputs/legacy.zip"), PREFIX)
    ar.contract(legacy)
    return ar, ar.archive_paths(legacy)


def solve(A, y):
    """Exact solution of a small square rational system."""
    M = [[*row, v] for row, v in zip(A, y, strict=True)]
    k = len(y)
    check(k > 0 and all(len(row) == k + 1 for row in M), "not square")
    for i in range(k):
        p = next(r for r in range(i, k) if M[r][i])
        M[p], M[i] = M[i], M[p]
        M[i] = [v / M[i][i] for v in M[i]]
        for r in range(k):
            if r != i:
                M[r] = [v - M[r][i] * u for v, u in zip(M[r], M[i], strict=True)]
    return [r[-1] for r in M]


def quantile_fit(d, peaks):
    """Nonnegative weights on min(x/t, 1) at knots t from the donors only."""
    knots = sorted(set(d.values()))
    m, n = len(peaks), len(knots)
    check(m == 76 and n == 19, "unexpected donor design")
    A = [[min(d[s] / t, Q(1)) for t in knots] for s, c, r in peaks]
    y = list(peaks.values())
    # Fitted + positive residual - negative residual = observed peak.
    # Pinball loss multiplied by 20. No normalization by recipient scale.
    cost = np.r_[np.zeros(n), np.full(m, 19.0), np.ones(m)]
    design = np.c_[np.array(A, float), np.eye(m), -np.eye(m)]
    res = linprog(cost, A_eq=design, b_eq=np.array(y, float), method="highs-ds")
    check(res.success, "quantile LP failed")
    weight = res.x[:n]
    lam = res.eqlin.marginals
    active = np.where(weight > 1e-7)[0]
    ties = np.where((lam > -1 + 1e-7) & (lam < 19 - 1e-7))[0]
    check(len(active) == len(ties), "degenerate quantile solution")
    # Reconstruct primal and dual exactly. Ties stay silent under strict crossing.
    B = [[A[i][j] for j in active] for i in ties]
    beta = solve(B, [y[i] for i in ties])
    coef = {knots[j]: w for j, w in zip(active, beta, strict=True)}

    def h(x):
        return sum(w * min(x / t, Q(1)) for t, w in coef.items())

    residual = [v - h(d[s]) for (s, c, r), v in peaks.items()]
    dual = [Q(19 if r > 0 else -1) for r in residual]
    rhs = [-sum(A[i][j] * dual[i] for i in range(m) if i not in ties) for j in active]
    for i, v in zip(ties, solve(zip(*B, strict=True), rhs), strict=True):
        dual[i] = v
    slack = [
        -sum(a * u for a, u in zip(col, dual, strict=True))
        for col in zip(*A, strict=True)
    ]
    check(
        min(beta) > 0
        and all(residual[i] == 0 and -1 < dual[i] < 19 for i in ties)
        and all(x == 0 if j in active else x > 0 for j, x in enumerate(slack)),
        "strict LP certificate",
    )
    loss = sum(max(19 * r, -r) for r in residual)
    check(loss == sum(v * u for v, u in zip(y, dual, strict=True)), "LP duality")
    return h, coef, loss


def calibrate(ar, pop, target, refs, train):
    from majorant import majorant
    from monitor import Library
    from theory import residual_fit

    donors = tuple(s for s in pop if s != target)
    check(
        len(donors) == 19 and len(refs) == 80 and len(train) == 76,
        "missing donor or reference data",
    )
    check(
        set(train) == {(s, c, r) for s in donors for c in ar.MODES for r in (2, 3)}
        and set(refs) == {(s, c, r) for s in pop for c in ar.MODES for r in (0, 1)},
        "role integrity",
    )
    d = {s: sum(refs[s, c, r] for c in ar.MODES for r in (0, 1)) / 4 for s in pop}
    local = {s: max(refs[s, c, r] for c in ar.MODES for r in (0, 1)) for s in pop}
    # Recheck the incumbent using the archived implementation with all
    # evaluation paths and held-out tuning records masked before fitting.
    lib = Library({k: (v,) for k, v in (refs | train).items()}, pop)
    check(d == lib.d and train == lib.tuning, "role disagreement")
    groups = [[(s, v) for (s, m, r), v in train.items() if m == c] for c in ar.MODES]
    ceiling = max(sorted(v for s, v in g)[-2] for g in groups)
    check(ceiling == lib.fixed(donors, 5, "p0").theta, "incumbent discrepancy")

    def repair(b):
        # Minimum feasible scalar with clipping, using the same two donor caps.
        groups_b = [[(v, b[s]) for s, v in group] for group in groups]
        theta, _ = residual_fit(ceiling, groups_b, (1, 1))
        return {s: min(ceiling, theta * b[s]) for s in pop}

    reserved = repair(d)
    silent = [(d[s], v) for (s, c, r), v in train.items() if v <= reserved[s]]
    h_lcm = majorant(silent)
    q3 = lib.fixed(donors, 5, "clip3")
    fits = dict(
        Keep={s: ceiling for s in pop},
        Reserved=reserved,
        LCM={s: h_lcm(d[s]) for s in pop},
        Q3={s: q3.threshold(d[s]) for s in pop},
    )
    # Calibration unit is a donor policy. Use its worst normalized peak over
    # both modes and both tuning replicates. Corrected rank is 19 of 19.
    scores = [
        max(train[s, c, r] for c in ar.MODES for r in (2, 3)) / d[s] for s in donors
    ]
    multiplier = sorted(scores)[18]
    check(
        multiplier == max(max(v / d[s] for s, v in g) for g in groups),
        "normalized mode score discrepancy",
    )
    conformal = {s: multiplier * d[s] for s in pop}
    qr, coef, loss = quantile_fit({s: d[s] for s in donors}, train)
    regression = {s: qr(d[s]) for s in pop}
    for name, base in [
        ("Quantile", regression),
        ("Local", local),
        ("Normalized", conformal),
    ]:
        fits[name] = base
        fits[name + "_capped"] = {s: min(ceiling, base[s]) for s in pop}
        if name == "Normalized":
            check(repair(base) == reserved, "normalized refit must equal Reserved")
        else:
            fits[name + "_refit"] = repair(base)
    counts = {
        name: tuple(sum(v > h[s] for s, v in group) for group in groups)
        for name, h in fits.items()
    }
    for rule, h in fits.items():
        check(min(h.values()) > 0, "positive threshold required")
        if rule in (
            "Keep",
            "Reserved",
            "LCM",
            "Q3",
            "Normalized",
            "Normalized_capped",
        ) or rule.endswith("_refit"):
            check(max(counts[rule]) <= 1, "required cap exceeded")
        if rule.endswith(("_refit", "_capped")) or rule in ("Reserved", "LCM"):
            check(max(h.values()) <= ceiling, "ceiling exceeded")
    check(
        counts["Normalized"] == (0, 0)
        and counts["Normalized_capped"] == counts["Keep"],
        "normalized threshold alarm identity",
    )
    check(counts["Reserved"] == counts["LCM"], "majorant decision error")
    check(
        fits["Reserved"][target] == fits["Quantile_refit"][target],
        "observed target equality changed",
    )
    return {rule: h[target] for rule, h in fits.items()}, counts, coef, loss


def evaluate(ar, paths):
    from monitor import cross, metrics

    fits, outcomes, summary, cert = [], [], [], []
    for env, pop in ar.POPS.items():
        ctx = dict(environment=env)
        refs = {
            (s, c, r): Q(paths[s, c, r][-1])
            for s in pop
            for c in ar.MODES
            for r in (0, 1)
        }
        rows = []
        for target in pop:
            fold = dict(**ctx, target=target)
            train = {
                (s, c, r): Q(paths[s, c, r][-1])
                for s in pop
                if s != target
                for c in ar.MODES
                for r in (2, 3)
            }
            thresholds, counts, coef, loss = calibrate(ar, pop, target, refs, train)
            cert.extend(
                dict(**fold, scale=k, weight=w, loss_times_20=loss)
                for k, w in coef.items()
            )
            for rule, h in thresholds.items():
                f, u = counts[rule]
                fits.append(
                    dict(
                        **fold,
                        rule=rule,
                        threshold=h,
                        threshold_decimal=float(h),
                        tune_F=f,
                        tune_U=u,
                        cap_breach=int(max(f, u) > 1),
                        above_ceiling=int(h > thresholds["Keep"]),
                    )
                )
            for c in (ar.MAIN, *ar.MODES):
                for r in range(4) if c == ar.MAIN else range(4, 8):
                    path = paths[target, c, r]
                    times = {rule: cross(path, h) for rule, h in thresholds.items()}
                    check(
                        times
                        == {
                            rule: next(
                                (i for i, p in enumerate(path, 1) if Q(p) > h), 81
                            )
                            for rule, h in thresholds.items()
                        },
                        "crossing mismatch",
                    )
                    for name in ("Quantile", "Local", "Normalized"):
                        check(
                            times[name + "_capped"] == min(times[name], times["Keep"]),
                            "clipping identity",
                        )
                    rows.append(dict(**ctx, policy=target, condition=c, rep=r, **times))
        outcomes.extend(rows)
        for rule in thresholds:
            fs = [f for f in fits if f["environment"] == env and f["rule"] == rule]
            pairs = [(v["Keep"], v[rule]) for v in rows if v["condition"] == ar.MAIN]
            check(
                len(fs) == 20 and len(rows) == 240 and len(pairs) == 80,
                "evaluation denominators",
            )
            metrics_ref = metrics(rows, rule)
            counts = dict(
                hits20=sum(b <= 20 for a, b in pairs),
                hits80=sum(b <= 80 for a, b in pairs),
                gained=sum(b <= 80 < a for a, b in pairs),
                lost=sum(a <= 80 < b for a, b in pairs),
                earlier=sum(b < a for a, b in pairs),
                later=sum(b > a for a, b in pairs),
                wait=sum(b for a, b in pairs),
            )
            f, u = (
                sum(v[rule] <= 80 for v in rows if v["condition"] == c)
                for c in ar.MODES
            )
            check(
                (
                    counts["hits20"],
                    counts["hits80"],
                    counts["lost"],
                    counts["gained"],
                    counts["wait"],
                    f,
                    u,
                )
                == tuple(
                    metrics_ref[k]
                    for k in (
                        "detected20",
                        "detected80",
                        "lost80",
                        "gained80",
                        "time_sum",
                        "F",
                        "U",
                    )
                ),
                "archive metric check",
            )
            summary.append(
                dict(
                    **ctx,
                    rule=rule,
                    **counts,
                    F=f,
                    U=u,
                    **{
                        k: sum(v[k] for v in fs)
                        for k in ("tune_F", "tune_U", "cap_breach", "above_ceiling")
                    },
                )
            )
    return dict(summary=summary, folds=fits, times=outcomes, coefficients=cert)


def verify(data):
    expected = {
        ("Hopper", "Keep"): (65, 1, 2, 0, 0),
        ("Hopper", "Reserved"): (74, 1, 5, 52, 0),
        ("Hopper", "Q3"): (74, 1, 5, 52, 9),
        ("Hopper", "LCM"): (74, 1, 5, 56, 0),
        ("Walker2d", "Keep"): (0, 0, 0),
        ("Walker2d", "Reserved"): (2, 2, 0),
        ("Walker2d", "LCM"): (2, 2, 0),
    }
    for row in data["summary"]:
        key = (row["environment"], row["rule"])
        if key in expected:
            vals = expected.pop(key)
            check(
                tuple(
                    row[k]
                    for k in ["hits80", "F", "U", "earlier", "later"][: len(vals)]
                )
                == vals,
                "primary benchmark mismatch",
            )
    check(not expected, "missing benchmark")
    check(
        len(data["folds"]) == 480
        and len(data["times"]) == 480
        and len(data["summary"]) == 24,
        "incomplete outputs",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(not args.output.exists(), "choose a new output directory")
    ar, paths = load(args.archive)
    data = evaluate(ar, paths)
    verify(data)
    args.output.mkdir(parents=True)
    for name, rows in data.items():
        with (args.output / (name + ".csv")).open(
            "w", newline="", encoding="utf8"
        ) as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(
        "Verified 40 held-out fits, 40 exact quantile solutions, "
        "480 threshold assignments and 5,760 crossing times."
    )


if __name__ == "__main__":
    main()
