"""Replay paired changes in reference scales and the Walker2d class comparison."""

import argparse
import csv
from fractions import Fraction as Q
from pathlib import Path
from statistics import median

from baselines import check, load

CAPS = (1, 1)


def scales(ar, peaks, pop, reps):
    return {
        s: sum(peaks[s, c, r] for c in ar.MODES for r in reps) / (2 * len(reps))
        for s in pop
    }


def tuning(ar, peaks, pop, target):
    groups = [
        [(s, peaks[s, c, r]) for s in pop if s != target for r in (2, 3)]
        for c in ar.MODES
    ]
    check([len(g) for g in groups] == [38, 38], "donor split")
    return groups


def ceilings(groups):
    return {
        "B0": max(sorted(v for s, v in g)[-2] for g in groups),
        "Lmax": max(v for g in groups for s, v in g),
    }


def fit(d, groups, ceiling, target):
    """Verify both the envelope and the minimax value by silent-set enumeration."""
    from envelope import supporting_candidates
    from extrema import reserved_hull
    from frontier import frontier, winners
    from minimax import bound, minimax
    from theory import residual_fit

    records = [[(d[s], v) for s, v in g] for g in groups]
    lines = supporting_candidates(records, CAPS, ceiling)
    delta, _ = minimax(records, CAPS, ceiling, lines)
    hulls = frontier(records, CAPS, ceiling)
    check(delta == winners(hulls)[0], "gap mismatch")
    F = {s: bound(lines, x) for s, x in d.items()}
    check(
        {s: min(h(x) for h in hulls) for s, x in d.items()} == F,
        "minimum mismatch",
    )
    lcm = reserved_hull(records, CAPS, ceiling)(d[target])
    theta, _ = residual_fit(ceiling, [[(v, x) for x, v in g] for g in records], CAPS)
    reserved = min(ceiling, theta * d[target])
    check(F[target] <= lcm <= reserved <= ceiling, "threshold order")
    return F, delta, lcm, reserved


def perturbations(ar, peaks):
    pop = ar.POPS["Hopper"]
    full = scales(ar, peaks, pop, (0, 1))
    rows = []
    for target in pop:
        groups = tuning(ar, peaks, pop, target)
        for name, L in ceilings(groups).items():
            F, delta, lcm, reserved = fit(full, groups, L, target)
            for rep in (0, 1):
                d = scales(ar, peaks, pop, (rep,))
                ratios = [d[s] / full[s] for s in pop]
                lo, hi = min(ratios), max(ratios)
                rho = hi / lo
                bound = L * (1 - 1 / rho)
                Ft, dt, lcmt, rt = fit(d, groups, L, target)
                worst = max(abs(Ft[s] - F[s]) for s in pop)
                check(
                    all(F[s] / rho <= Ft[s] <= F[s] * rho for s in pop)
                    and abs(dt - delta) <= worst <= bound,
                    "perturbation bound",
                )
                rows.append(
                    dict(
                        target=target,
                        ceiling=name,
                        L=L,
                        replicate=rep,
                        lower=lo,
                        upper=hi,
                        rho=rho,
                        abs_bound=bound,
                        relative_bound=bound / L,
                        delta=delta,
                        delta_new=dt,
                        delta_abs=abs(dt - delta),
                        delta_relative=abs(dt - delta) / L,
                        F=F[target],
                        F_new=Ft[target],
                        F_abs=abs(Ft[target] - F[target]),
                        F_relative=abs(Ft[target] - F[target]) / L,
                        F_worst=worst,
                        F_worst_relative=worst / L,
                        LCM=lcm,
                        LCM_new=lcmt,
                        LCM_change=abs(lcmt / lcm - 1),
                        Reserved=reserved,
                        Reserved_new=rt,
                        LCM_hits=sum(
                            peaks[target, ar.MAIN, r] > lcmt for r in range(4)
                        ),
                        Reserved_hits=sum(
                            peaks[target, ar.MAIN, r] > rt for r in range(4)
                        ),
                    )
                )
    return rows


def monotone(groups, d, L, x):
    """Smallest attainable height at x if concavity alone is removed."""
    levels = [Q(0)]
    for group in groups:
        remaining = 1 - sum(v > L for s, v in group)
        check(remaining >= 0, "infeasible ceiling")
        left = sorted((v for s, v in group if v <= L and d[s] <= x), reverse=True)
        if remaining < len(left):
            levels.append(left[remaining])
    z = max(levels)
    # The largest nondecreasing curve with height z at x equals z up through
    # x and L above x. Check exact feasibility and failure at every lower z.
    check(
        all(sum(v > (z if d[s] <= x else L) for s, v in g) <= 1 for g in groups),
        "infeasible step",
    )
    check(
        z == 0
        or any(sum((v >= z if d[s] <= x else v > L) for s, v in g) > 1 for g in groups),
        "step lower bound",
    )
    return z


def walker(ar, peaks, paths):
    from monitor import cross
    from theory import residual_fit

    pop = ar.POPS["Walker2d"]
    d = scales(ar, peaks, pop, (0, 1))
    q = {s: max(peaks[s, c, r] for c in ar.MODES for r in (0, 1)) for s in pop}
    rows = []
    for target in pop:
        groups = tuning(ar, peaks, pop, target)
        L = ceilings(groups)["B0"]
        F, delta, lcm, reserved = fit(d, groups, L, target)
        floor = monotone(groups, d, L, d[target])
        check(0 <= floor <= F[target] == lcm and delta == 0, "shape order")
        beta, _ = residual_fit(L, [[(v, q[s]) for s, v in g] for g in groups], CAPS)
        refit = {s: min(L, beta * q[s]) for s in pop}
        counts = [sum(v > refit[s] for s, v in g) for g in groups]
        raw = [sum(v > q[s] for s, v in g) for g in groups]
        check(max(counts) <= 1 and max(refit.values()) <= L, "local refit")
        check(
            any(sum(v > L or v >= beta * q[s] for s, v in g) > 1 for g in groups),
            "local multiplier not minimal",
        )
        thresholds = dict(
            B0=L,
            Reserved=reserved,
            LCM=lcm,
            concave=F[target],
            monotone=floor,
            local=q[target],
            refit=refit[target],
        )
        for c in (ar.MAIN, *ar.MODES):
            for r in range(4) if c == ar.MAIN else range(4, 8):
                path = paths[target, c, r]
                times = {k: cross(path, h) for k, h in thresholds.items()}
                check(
                    times
                    == {
                        k: next((j for j, y in enumerate(path, 1) if Q(y) > h), 81)
                        for k, h in thresholds.items()
                    }
                    and times["monotone"] <= times["concave"] <= times["B0"]
                    and times["refit"] <= times["B0"],
                    "Walker2d crossings",
                )
                rows.append(
                    dict(
                        target=target,
                        condition=c,
                        replicate=r,
                        peak=peaks[target, c, r],
                        raw_tune_F=raw[0],
                        raw_tune_U=raw[1],
                        refit_tune_F=counts[0],
                        refit_tune_U=counts[1],
                        beta=beta,
                        **{k + "_height": h for k, h in thresholds.items()},
                        **times,
                    )
                )
    return rows


def summarize(ar, perturb, walks):
    for name in ("B0", "Lmax"):
        for rep in (0, 1):
            rows = [
                w for w in perturb if w["replicate"] == rep and w["ceiling"] == name
            ]
            check(len(rows) == 20, "missing folds")
            print("Hopper", name, rep)
            for key in (
                "lower",
                "upper",
                "rho",
                "abs_bound",
                "relative_bound",
                "delta_abs",
                "delta_relative",
                "F_abs",
                "F_relative",
                "F_worst",
                "F_worst_relative",
                "LCM_change",
            ):
                values = [w[key] for w in rows]
                print(
                    " ", key, "median", float(median(values)), "max", float(max(values))
                )
            print(
                "  hits",
                {k: sum(w[k] for w in rows) for k in ("LCM_hits", "Reserved_hits")},
            )
    inc = [w for w in walks if w["condition"] == ar.MAIN]
    check(len(inc) == 80 and len(walks) == 240, "Walker2d denominator")
    for name in ("B0", "Reserved", "LCM", "concave", "monotone", "local", "refit"):
        print(
            "Walker2d",
            name,
            "hits",
            sum(w[name] <= 80 for w in inc),
            "also raw",
            sum(max(w[name], w["local"]) <= 80 for w in inc),
            "also refit",
            sum(max(w[name], w["refit"]) <= 80 for w in inc),
            "F/U",
            [
                sum(w[name] <= 80 for w in walks if w["condition"] == c)
                for c in ar.MODES
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(not args.output.exists(), "choose a new output directory")
    ar, paths = load(args.archive)
    peaks = {k: Q(p[-1]) for k, p in paths.items()}
    perturb = perturbations(ar, peaks)
    walks = walker(ar, peaks, paths)
    summarize(ar, perturb, walks)
    args.output.mkdir(parents=True)
    for name, rows in (("perturbations", perturb), ("walker", walks)):
        with (args.output / (name + ".csv")).open(
            "w", newline="", encoding="utf8"
        ) as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(
                {k: float(v) if isinstance(v, Q) else v for k, v in row.items()}
                for row in rows
            )


if __name__ == "__main__":
    main()
