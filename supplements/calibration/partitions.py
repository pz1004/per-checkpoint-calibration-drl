"""Held-out recoverability by incident condition and target-policy sensitivity.

From a fresh output directory run
    python -B path/to/partitions.py path/to/compatibility-archive

The ceiling is the largest donor tuning peak. All four baseline incident
conditions use the same fitted thresholds. Repeated settings exist only for
the gradual change with updating and the nominal controls. Omissions drop
all evaluations of one target without changing any fitted thresholds.
"""

import csv
import sys
from fractions import Fraction
from pathlib import Path

RULES = ("incumbent", "U", "W", "F", "reserved", "majorant", "pooled")


def write(stem, rows):
    with open(stem + ".csv", "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def thresholds(groups, x):
    from extrema import reserved_hull
    from frontier import frontier, winners
    from level_drop import pooled
    from theory import require, residual_fit

    caps = (1, 1)
    require(len(groups) == 2 and all(len(g) == 38 for g in groups), "donors")
    ceiling = max(y for g in groups for _, y in g)
    theta, _ = residual_fit(ceiling, [[(y, d) for d, y in g] for g in groups], caps)

    # Enumerate maximal feasible alarm sets. Each has a least majorant.
    # A unique minimizing majorant gives a common least optimal curve.
    hulls = frontier(groups, caps, ceiling)
    gap, best = winners(hulls)
    require(len(best) == 1, "the full-reference comparison requires a least optimum")
    floor = min(h(x) for h in hulls)
    lower = next(iter(best))(x)
    upper = min(ceiling, floor + gap)
    reserved = min(ceiling, theta * x)
    lcm = reserved_hull(groups, caps, ceiling)(x)
    require(floor <= lower <= upper <= ceiling, "extreme thresholds")
    require(floor <= lcm <= reserved <= ceiling, "Reserved and LCM")
    return int(gap > 0), dict(
        incumbent=ceiling,
        U=upper,
        W=lower,
        F=floor,
        reserved=reserved,
        majorant=lcm,
        pooled=pooled(groups, caps),
    )


def evaluate():
    from archive_data import MAIN, MODES, POPS, ROLES, SECONDARY, SETTINGS, settings
    from level_drop import records
    from monitor import cross
    from theory import require

    panels = settings()[0]
    for name in SETTINGS:
        if name == "policy_mad":
            continue
        panel = panels[name]
        extra = SECONDARY if name == "baseline" else ()
        for env, population in POPS.items():
            for target in population:
                x = (
                    sum(
                        Fraction(panel[target, g, r][-1])
                        for g in MODES
                        for r in ROLES["scale"]
                    )
                    / 4
                )
                groups = records(panel, [s for s in population if s != target])
                conflict, heights = thresholds(groups, x)
                for condition in (MAIN, *extra, *MODES):
                    role = "nominal_test" if condition in MODES else "new_incident_test"
                    for rep in ROLES[role]:
                        path = panel[target, condition, rep]
                        times = {k: cross(path, v) for k, v in heights.items()}
                        require(
                            all(
                                (path[-1] > heights[k]) == (times[k] <= 80)
                                for k in RULES
                            ),
                            "crossing endpoint",
                        )
                        yield dict(
                            setting=name,
                            environment=env,
                            target=target,
                            condition=condition,
                            rep=rep,
                            conflict=conflict,
                            **times,
                        )


def describe(rows, t):
    from theory import require

    def unique(rs):
        return len({(r["target"], r["rep"]) for r in rs})

    hits = {k: sum(r[k] <= t for r in rows) for k in RULES}
    gains = [r for r in rows if r["W"] <= t < r["U"]]
    earlier = [r for r in rows if r["W"] <= t and r["W"] < r["U"]]
    require(hits["W"] - hits["U"] == len(gains), "unpaired gains")
    return dict(
        evaluations=len(rows),
        runs=unique(rows),
        policies=len({r["target"] for r in rows}),
        fits=len({(r["target"], r["setting"]) for r in rows}),
        **hits,
        every=hits["U"],
        some=len(gains),
        larger_gap=hits["F"] - hits["W"],
        infeasible=len(rows) - hits["F"],
        gained_runs=unique(gains),
        gained_policies=len({r["target"] for r in gains}),
        earlier=len(earlier),
        earlier_runs=unique(earlier),
        earlier_policies=len({r["target"] for r in earlier}),
        windows_saved=sum(min(r["U"], t + 1) - min(r["W"], t + 1) for r in rows),
        **{k + "_wait": sum(min(r[k] - 1, t) for r in rows) for k in RULES},
    )


def summarize(rows):
    from archive_data import MAIN, MODES, POPS, SECONDARY
    from theory import require

    summary, omissions = [], []
    for env in POPS:
        for baseline in (True, False):
            for conflicts in (False, True):
                sub = [
                    r
                    for r in rows
                    if r["environment"] == env
                    and (not baseline or r["setting"] == "baseline")
                    and (not conflicts or r["conflict"])
                ]
                group = dict(
                    environment=env,
                    scores="baseline" if baseline else "nine",
                    subset="conflicts" if conflicts else "all",
                )
                extra = SECONDARY if baseline else ()
                for condition in (MAIN, *extra, *MODES):
                    data = [r for r in sub if r["condition"] == condition]
                    for t in (80,) if condition in MODES else (20, 80):
                        out = describe(data, t)
                        require(len(data) == 4 * out["fits"], "paired inventory")
                        summary.append(
                            dict(**group, condition=condition, deadline=t, **out)
                        )
                    for omit in sorted({r["target"] for r in data}):
                        kept = [r for r in data if r["target"] != omit]
                        omissions.append(
                            dict(
                                **group,
                                condition=condition,
                                omitted_target=omit,
                                **describe(kept, 80),
                            )
                        )
    return summary, omissions


def resample(rows):
    """Resample whole Hopper targets jointly across conditions and scores."""
    import numpy as np
    from archive_data import MAIN, MODES, POPS
    from theory import require

    policies = POPS["Hopper"]
    draws = np.random.default_rng(20261128).multinomial(
        20, np.full(20, 1 / 20), size=10000
    )
    for baseline in (True, False):
        # The primary score gives four incidents per policy. In sensitivity
        # analysis each policy can contribute a different number of conflicts.
        sub = [
            r
            for r in rows
            if r["environment"] == "Hopper"
            and (r["setting"] == "baseline" if baseline else r["conflict"])
        ]
        for condition, measure in (
            (MAIN, "detection"),
            (MODES[0], "frozen_alarms"),
            (MODES[1], "updating_alarms"),
            (MAIN, "waiting_saved"),
        ):
            blocks = [
                [r for r in sub if r["target"] == s and r["condition"] == condition]
                for s in policies
            ]
            n = np.array([len(b) for b in blocks])
            require(np.all(n == 4) if baseline else np.all(n > 0), "bootstrap support")
            waiting = measure == "waiting_saved"
            factor = 1 if waiting else 100
            gains = np.array(
                [
                    sum(
                        (r["U"] - r["W"]) if waiting else int(r["W"] <= 80 < r["U"])
                        for r in b
                    )
                    for b in blocks
                ]
            )
            total = draws @ gains
            rates = (total * factor) / (draws @ n)
            low, high = np.percentile(rates, [2.5, 97.5])
            yield dict(
                scores="baseline" if baseline else "nine",
                subset="all" if baseline else "conflicts",
                measure=measure,
                unit="windows_per_incident" if waiting else "percentage_points",
                evaluations=n.sum(),
                policies_with_gain=(gains > 0).sum(),
                estimate=f"{gains.sum()*factor/n.sum():.8f}",
                low=f"{low:.8f}",
                high=f"{high:.8f}",
                zero_draws=(total == 0).sum(),
            )


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "compatibility-archive")
    sys.path.insert(0, str(folder.resolve()))
    from theory import require

    rows = list(evaluate())
    require(len(rows) == 4800, "incomplete evaluation paths")
    summary, omissions = summarize(rows)
    write("paths", rows)
    write("summary", summary)
    write("omissions", omissions)
    write("bootstrap", list(resample(rows)))
    print(len(rows), "paths,", len(summary), "summaries,", len(omissions), "omissions")


if __name__ == "__main__":
    main()
