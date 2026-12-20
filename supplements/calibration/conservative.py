"""Pass the path of the unpacked compatibility-archive or run in its parent.

Compute both incumbent choices from nominal donor records. Verify the minimax
gap and the least optimal curve independently by enumerating maximal alarm sets.
"""

import csv
import statistics
import sys
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path


def main():
    folder = Path(
        sys.argv[1] if len(sys.argv) > 1 else "compatibility-archive"
    ).resolve()
    sys.path.insert(0, str(folder))
    from archive_data import MAIN, MODES, POPS, ROLES, SETTINGS, settings
    from envelope import supporting_candidates
    from extrema import mandatory, reserved_hull
    from frontier import frontier, winners
    from level_drop import pooled, records
    from minimax import bound, minimax
    from monitor import cross
    from theory import require

    paths = settings()[0]
    labels = ("F", "W", "U", "incumbent", "pooled", "majorant")
    fits, events = [], []
    for name in SETTINGS:
        if name == "policy_mad":
            continue
        panel = paths[name]
        for env, population in POPS.items():
            for target in (*population, None):
                groups = records(panel, [s for s in population if s != target])
                caps = (1, 1) if target else (2, 2)
                B = pooled(groups, caps)
                higher = sorted({y for g in groups for _, y in g if y > B})
                answers = {}
                for L in sorted({higher[0], higher[-1]}):
                    lines = supporting_candidates(groups, caps, L)
                    delta, _ = minimax(groups, caps, L, lines)
                    answers[L] = delta
                    if not target:
                        continue

                    @lru_cache(None)
                    def U(x, L=L, lines=lines, delta=delta):
                        return min(L, bound(lines, x) + delta)

                    W, ok = mandatory(groups, caps, U)
                    hulls = frontier(groups, caps, L)
                    value, best = winners(hulls)
                    if not delta:
                        W, ok = next(iter(best)), True
                    require(value == delta and ok and best == {W}, "optima disagree")
                    x = (
                        sum(
                            Q(panel[target, g, r][-1])
                            for g in MODES
                            for r in ROLES["scale"]
                        )
                        / 4
                    )
                    require(
                        bound(lines, x) == min(h(x) for h in hulls),
                        "target minima differ",
                    )
                    heights = dict(
                        F=bound(lines, x),
                        W=W(x),
                        U=U(x),
                        incumbent=L,
                        pooled=B,
                        majorant=reserved_hull(groups, caps, L)(x),
                    )
                    require(heights["F"] <= W(x) <= U(x) <= L, "ordered bounds")
                    for c in (MAIN, *MODES):
                        for rep in ROLES[
                            "new_incident_test" if c == MAIN else "nominal_test"
                        ]:
                            times = {
                                label: cross(panel[target, c, rep], h)
                                for label, h in heights.items()
                            }
                            events.append(
                                dict(
                                    setting=name,
                                    environment=env,
                                    target=target,
                                    condition=c,
                                    rep=rep,
                                    conflict=int(delta > 0),
                                    first=int(higher[0] == L),
                                    maximum=int(higher[-1] == L),
                                    **times,
                                )
                            )
                fits.append(
                    dict(
                        setting=name,
                        environment=env,
                        target=target,
                        B=B,
                        first=higher[0],
                        maximum=higher[-1],
                        gap_first=answers[higher[0]],
                        gap_max=answers[higher[-1]],
                    )
                )
    require(len(fits) == 378, "fit count")
    for name, rows in [("ceilings", fits), ("times", events)]:
        with open(name + ".csv", "x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for choice, field in [("first", "gap_first"), ("maximum", "gap_max")]:
        subset = [f for f in fits if f[field] > 0]
        print(
            choice,
            len(subset),
            "conflicts, identical ceilings",
            sum(f["first"] == f["maximum"] for f in subset),
        )
        print(
            "median increase",
            float(statistics.median(100 * (f[choice] / f["B"] - 1) for f in subset)),
        )
        for env in POPS:
            sub = [f for f in subset if f["environment"] == env and f["target"]]
            allpaths = [
                r
                for r in events
                if r["environment"] == env and r[choice] and r["condition"] == MAIN
            ]
            require(len(allpaths) == 720, "missing incidents")
            print(
                "All 720 incident evaluations",
                env,
                {k: sum(r[k] <= 80 for r in allpaths) for k in labels},
            )
            print(
                env,
                len(sub),
                "held-out conflicts",
                len([f for f in sub if f["first"] == f["maximum"]]),
                "same ceilings",
            )
            ev = [
                r
                for r in events
                if r["environment"] == env and r[choice] and r["conflict"]
            ]
            require(len(ev) == 12 * len(sub), "event count")
            for c in (MAIN, *MODES):
                rr = [r for r in ev if r["condition"] == c]
                print(
                    c,
                    len(rr),
                    "evaluations",
                    len({(r["target"], r["rep"]) for r in rr}),
                    "distinct",
                )
                for t in (20, 80) if c == MAIN else (80,):
                    print(t, {k: sum(r[k] <= t for r in rr) for k in labels})
                    gains = [r for r in rr if r["W"] <= t < r["U"]]
                    print(
                        "W over U",
                        len(gains),
                        len({(r["target"], r["rep"]) for r in gains}),
                        "distinct gains",
                    )
                print(
                    "U to W windows saved, earlier",
                    sum(r["U"] - r["W"] for r in rr),
                    sum(r["U"] > r["W"] for r in rr),
                )
                print("W losses to B0", sum(r["pooled"] <= 80 < r["W"] for r in rr))
    print(
        "Differing conflict flags",
        sum((f["gap_first"] > 0) != (f["gap_max"] > 0) for f in fits),
    )
    print(
        "Unequal ceilings in held-out conflicts",
        [
            (r["target"], r["setting"], float(r["gap_first"]), float(r["gap_max"]))
            for r in fits
            if r["target"] and r["first"] != r["maximum"] and r["gap_max"]
        ],
    )


if __name__ == "__main__":
    main()
