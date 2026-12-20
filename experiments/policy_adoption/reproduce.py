"""Replay the two policy-library deployment decisions from archived GLR paths."""

import argparse
import csv
import itertools
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text())
PRIMARY = P["primary"]
MODES = ("stable_frozen", "stable_updating")
CONDITIONS = (PRIMARY, *P["secondary"])
DEADLINES = tuple(P["deadlines"])
MISS = P["miss"]
ZERO = Q(0)


def require(test, message):
    if not test:
        raise ValueError(message)


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def save(path, records):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_paths(base):
    metadata = {}
    for r in rows(base / "streams.csv"):
        if r["statistic"] == "GLR":
            key = (int(r["checkpoint_seed"]), r["condition"], int(r["replicate"]))
            require(r["stream_id"] not in metadata, "duplicate metadata")
            metadata[r["stream_id"]] = (key, float(r["maximum"]))
    traces = defaultdict(list)
    for r in rows(base / "paths.csv"):
        _, stat, name = r["stream_key"].split(":")
        if stat == "GLR":
            path = traces[name]
            require(int(r["index"]) == len(path) + 1, "index gap: " + name)
            path.append(float(r["value"]))
    for r in rows(HERE / "nominal_paths.csv"):
        name = r.pop("stream_id")
        require(name not in traces and list(r) == list(map(str, range(1, 81))), name)
        traces[name] = list(map(float, r.values()))
    require(traces.keys() == metadata.keys(), "missing or extra paths")
    result = {}
    for name, path in traces.items():
        key, peak = metadata[name]
        require(
            len(path) == 80
            and all(math.isfinite(x) and x >= 0 for x in path)
            and max(path) == peak
            and key not in result,
            name,
        )
        result[key] = tuple(itertools.accumulate(path, max))
    expected = {
        (s, c, r)
        for seeds in P["populations"].values()
        for s in seeds
        for c in (*CONDITIONS, *MODES)
        for r in range(8 if c in MODES else 4)
    }
    require(result.keys() == expected and len(result) == 1280, "unbalanced archive")
    return result


def floor_float(value):
    """Largest binary64 no greater than the exact threshold for binary64 paths."""
    x = float(value)
    return math.nextafter(x, -math.inf) if Q(x) > value else x


class Library:
    def __init__(self, paths, seeds):
        self.paths = paths
        self.scale = {}
        self.tuning = {}
        for s in seeds:
            maxima = [Q(paths[s, c, r][-1]) for c in MODES for r in (0, 1)]
            self.scale[s] = sum(maxima) / 4
            require(self.scale[s] > 0, f"zero scale at {s}")
            for c in MODES:
                m = tuple(Q(paths[s, c, r][-1]) for r in (2, 3))
                self.tuning[s, c] = (m, tuple(v / self.scale[s] for v in m))
        # Caches belong to this replay instance; the masking checks use fresh ones.
        self.fit = lru_cache(maxsize=None)(self._fit)
        self.pair = lru_cache(maxsize=20000)(self._pair)

    def _fit(self, donors, percent):
        cap = len(donors) * 2 * percent // 100
        return tuple(
            max(
                sorted(
                    (v for s in donors for v in self.tuning[s, c][shape]), reverse=True
                )[cap]
                for c in MODES
            )
            for shape in (0, 1)
        )

    def _pair(self, seed, condition, rep, levels):
        path = self.paths[seed, condition, rep]
        return tuple(
            1 + bisect_right(path, floor_float(h))
            for h in (levels[0], levels[1] * self.scale[seed])
        )


def without(seeds, seed):
    return tuple(s for s in seeds if s != seed)


def choice(lib, donors, percent, known, inner_rows=None):
    levels = lib.fit(donors, percent)
    pairs = []
    nominal = [[0, 0], [0, 0]]
    for s in donors:
        inner = lib.fit(without(donors, s), percent)
        incident_levels = levels if known else inner
        for r in range(2 if known else 4):
            a, b = lib.pair(s, PRIMARY, r, incident_levels)
            pairs.append((a, b))
            if inner_rows is not None:
                inner_rows.append(
                    dict(
                        seed=s,
                        condition=PRIMARY,
                        rep=r,
                        pooled=a,
                        scaled=b,
                        pooled_level=incident_levels[0],
                        scaled_level=incident_levels[1],
                    )
                )
        for i, c in enumerate(MODES):
            for r in (2, 3):
                a, b = lib.pair(s, c, r, inner)
                nominal[i][0] += a <= 80
                nominal[i][1] += b <= 80
                if inner_rows is not None:
                    inner_rows.append(
                        dict(
                            seed=s,
                            condition=c,
                            rep=r,
                            pooled=a,
                            scaled=b,
                            pooled_level=inner[0],
                            scaled_level=inner[1],
                        )
                    )
    counts = {}
    for t in DEADLINES:
        counts.update(
            {
                f"old{t}": sum(a <= t for a, b in pairs),
                f"lost{t}": sum(a <= t < b for a, b in pairs),
                f"gain{t}": sum(b <= t < a for a, b in pairs),
            }
        )
    incident = bool(
        counts["old80"]
        and counts["gain80"]
        and not counts["lost20"]
        and not counts["lost80"]
    )
    for i, m in enumerate(("frozen", "updating")):
        counts["nominal_keep_" + m], counts["nominal_replace_" + m] = nominal[i]
    return levels, dict(
        incident=int(incident), nominal=int(all(b <= a for a, b in nominal)), **counts
    )


def check_withheld(lib, donors, targets, percent, known, expected):
    # Delete or permute every evaluation trace before reconstructing the fit and choice.
    data = {k: v for k, v in lib.paths.items() if k[0] in set(donors + targets)}
    withheld = [
        k
        for k in data
        if k[0] in targets
        and (
            (k[1] in MODES and k[2] >= 4)
            or (k[1] not in MODES and (not known or k[2] >= 2))
        )
    ]
    removed = {k: v for k, v in data.items() if k not in set(withheld)}
    permuted = dict(removed)
    for k, other in zip(withheld, reversed(withheld), strict=True):
        permuted[k] = data[other]
    for inputs in (removed, permuted):
        masked = Library(inputs, sorted(set(donors + targets)))
        require(
            choice(masked, donors, percent, known) == expected,
            "evaluation altered decision",
        )
        require(
            all(masked.scale[s] == lib.scale[s] for s in targets), "onboarding changed"
        )


def historical(lib):
    totals = Counter()
    max_gap = 0.0
    records = list(rows(HERE / "disjoint_thresholds.csv"))
    require(
        len(records) == len({r["checkpoint_seed"] for r in records}) == 40,
        "frozen rows",
    )
    for r in records:
        s = int(r["checkpoint_seed"])
        seeds = tuple(P["populations"]["Hopper" if s < 800 else "Walker2d"])
        levels = lib.fit(without(seeds, s), 0)
        h = levels[1] * lib.scale[s]
        archived = float(r["threshold"])
        max_gap = max(max_gap, abs(float(h) - archived))
        require(math.isclose(float(h), archived, rel_tol=1e-14), "disjoint threshold")
        for c in (*MODES, *CONDITIONS):
            for rep in range(4, 8) if c in MODES else range(4):
                hit_time = 1 + bisect_right(lib.paths[s, c, rep], archived)
                require(lib.pair(s, c, rep, levels)[1] == hit_time, "disjoint crossing")
                totals[r["panel"], c] += hit_time <= 80
    for panel, expected in [("D", (0, 1, 52)), ("E", (0, 0, 0))]:
        require(
            tuple(totals[panel, c] for c in (*MODES, PRIMARY)) == expected,
            "disjoint counts",
        )
    return dict(
        frozen_counts={p: [totals[p, c] for c in (*MODES, PRIMARY)] for p in "DE"},
        maximum_threshold_difference=max_gap,
        paired_crossing_times=960,
    )


def verify_identity():
    tests = 0
    for peaks in itertools.combinations_with_replacement(range(4), 3):
        for other in ((), (0, 2), (1, 1), (2, 3)):
            groups = [peaks, other]
            for q1, q2 in itertools.product(range(4), range(len(other) + 1)):
                bounds = [
                    v[q] for v, q in zip(groups, (q1, q2), strict=True) if q < len(v)
                ]
                for h in (Q(1, 2), 1, Q(3, 2), 2, Q(5, 2), 3, 4):
                    direct = all(
                        sum(x <= h for x in v) <= q
                        for v, q in zip(groups, (q1, q2), strict=True)
                    )
                    require(
                        direct == (not bounds or h < min(bounds)),
                        "partial retention with ties",
                    )
                    for caps in ((0, 0), (1, 0), (1, 1)):
                        tuning = ((1, 2, 2), (1, 3))
                        lo = max(
                            sorted(g, reverse=True)[k]
                            for g, k in zip(tuning, caps, strict=True)
                        )
                        within = all(
                            sum(x > h for x in g) <= k
                            for g, k in zip(tuning, caps, strict=True)
                        )
                        require(
                            (within and direct)
                            == (h >= lo and (not bounds or h < min(bounds))),
                            "closed lower and open upper bounds",
                        )
                        tests += 1
    return tests


def frontier(lib, donors, known, levels, context):
    ids = [(s, r) for s in donors for r in range(2 if known else 4)]
    tuning = [sorted(v for s in donors for v in lib.tuning[s, c][1]) for c in MODES]
    result = []
    for t in DEADLINES:
        peaks = {
            k: Q(lib.paths[k[0], PRIMARY, k[1]][t - 1]) / lib.scale[k[0]] for k in ids
        }
        old = {k for k in ids if lib.pair(k[0], PRIMARY, k[1], levels)[0] <= t}
        sorted_old = sorted(peaks[k] for k in old)
        misses = sorted(peaks[k] for k in ids if k not in old)
        breaks = sorted(set(itertools.chain(*tuning, peaks.values())) - {ZERO})
        cuts = [ZERO, *breaks]
        for i, left in enumerate(cuts):
            right = cuts[i + 1] if i + 1 < len(cuts) else None
            intervals = [("open", (left + right) / 2 if right else left + 1)]
            if left:
                intervals.insert(0, ("equal", left))
            for kind, h in intervals:
                retained = len(old) - bisect_right(sorted_old, h)
                gains = len(misses) - bisect_right(misses, h)
                frozen, updating = (len(x) - bisect_right(x, h) for x in tuning)
                result.append(
                    dict(
                        **context,
                        deadline=t,
                        cell=kind,
                        left=left,
                        right=left if kind == "equal" else (right or "inf"),
                        sample=float(h),
                        frozen=frozen,
                        updating=updating,
                        old=len(old),
                        retained=retained,
                        lost=len(old) - retained,
                        old_misses=len(misses),
                        gained=gains,
                        old_at_left=" ".join(
                            f"{s}/{r}" for s, r in sorted(old) if peaks[s, r] == left
                        ),
                    )
                )
    return result


def evaluate(lib, donors, targets, percent, known, context, detailed, stores):
    inner = [] if detailed else None
    levels, action = choice(lib, donors, percent, known, inner)
    if detailed:
        check_withheld(lib, donors, targets, percent, known, (levels, action))
        stores["source_predictions"].extend(dict(**context, **r) for r in inner)
        stores["frontiers"].extend(frontier(lib, donors, known, levels, context))
    cap = 2 * len(donors) * percent // 100
    spend = {}
    for i, shape in enumerate(("pooled", "scaled")):
        for c in MODES:
            vals = [x for s in donors for x in lib.tuning[s, c][i]]
            spent = sum(x > levels[i] for x in vals)
            require(spent <= cap, "tuning cap")
            spend[shape + "_" + c] = spent
            # Refit the same shape with a common positive multiple. The cutoff
            # rescales inversely and every final threshold is identical.
        if detailed:
            for factor in (Q(1), Q(7, 3)):
                scaled = max(
                    sorted(
                        (x / factor for s in donors for x in lib.tuning[s, c][i]),
                        reverse=True,
                    )[cap]
                    for c in MODES
                )
                require(scaled * factor == levels[i], "common-rescaling control")
    stores["choices"].append(
        dict(
            **context,
            donors=" ".join(map(str, donors)),
            cap=cap,
            pooled_level=levels[0],
            scaled_level=levels[1],
            **action,
            **spend,
        )
    )
    result = []
    for s in targets:
        for c in (*MODES, *CONDITIONS):
            reps = range(4, 8) if c in MODES else range(2 if known else 0, 4)
            for r in reps:
                a, b = lib.pair(s, c, r, levels)
                times = dict(
                    keep=a,
                    replace=b,
                    incident=b if action["incident"] else a,
                    nominal=b if action["nominal"] else a,
                    either=min(a, b),
                )
                result.append(dict(seed=s, condition=c, rep=r, **times))
                if detailed:
                    stores["predictions"].append(
                        dict(
                            **context,
                            seed=s,
                            condition=c,
                            rep=r,
                            local_scale=lib.scale[s],
                            pooled_threshold=levels[0],
                            scaled_threshold=levels[1] * lib.scale[s],
                            **times,
                        )
                    )
    return result


def summaries(data, choices, context, detailed, stores):
    groups = {
        c: [r for r in data if r["condition"] == c] for c in (*CONDITIONS, *MODES)
    }
    for rule in P["rules"]:
        nom = [sum(r[rule] <= 80 for r in groups[c]) for c in MODES]
        if detailed:
            for c in MODES:
                counts = Counter(r[rule] for r in groups[c])
                at_risk = len(groups[c])
                for t in range(1, 81):
                    n = counts[t]
                    stores["nominal_timing"].append(
                        dict(
                            **context,
                            rule=rule,
                            mode=c,
                            window=t,
                            at_risk=at_risk,
                            first_alarms=n,
                            hazard=n / at_risk if at_risk else "",
                            cumulative_risk=(len(groups[c]) - at_risk + n)
                            / len(groups[c]),
                        )
                    )
                    at_risk -= n
        for c in CONDITIONS:
            for t in DEADLINES:
                cases = groups[c]
                old = [r for r in cases if r["keep"] <= t]
                lost = [r for r in old if r[rule] > t]
                gained = [r for r in cases if r[rule] <= t < r["keep"]]
                joint = [r for r in old if r[rule] <= t]
                adoptions = (
                    sum(x[rule] for x in choices)
                    if rule in ("nominal", "incident")
                    else len(choices)
                    if rule == "replace"
                    else 0
                    if rule == "keep"
                    else ""
                )
                stores["results"].append(
                    dict(
                        **context,
                        condition=c,
                        rule=rule,
                        deadline=t,
                        decisions=len(choices),
                        adoptions=adoptions,
                        n=len(cases),
                        old=len(old),
                        old_misses=len(cases) - len(old),
                        retained=len(joint),
                        lost=len(lost),
                        gained=len(gained),
                        detected=len(joint) + len(gained),
                        policies=len({r["seed"] for r in cases}),
                        policies_lost=len({r["seed"] for r in lost}),
                        policies_gained=len({r["seed"] for r in gained}),
                        frozen_alarms=nom[0],
                        updating_alarms=nom[1],
                        nominal_n_per_mode=len(groups[MODES[0]]),
                        restricted_mean=sum(r[rule] for r in cases) / len(cases),
                        joint_n=len(joint),
                        joint_delay=(
                            sum(r[rule] - r["keep"] for r in joint) / len(joint)
                            if joint
                            else ""
                        ),
                    )
                )


def main(base, output):
    paths = load_paths(base)
    all_seeds = tuple(itertools.chain.from_iterable(P["populations"].values()))
    lib = Library(paths, all_seeds)
    checks = dict(
        historical_disjoint=historical(lib), partial_retention_checks=verify_identity()
    )
    manifest = {
        (int(r["target"]), int(r["inner_held_out"])): r
        for r in rows(HERE / "folds.csv")
    }
    require(len(manifest) == 760, "fold inventory")
    stores = defaultdict(list)
    for env, population in P["populations"].items():
        for deleted in [None, *population]:
            seeds = without(population, deleted)
            detailed = deleted is None
            for percent, study in itertools.product(
                P["allowance_percent"], ("new", "known")
            ):
                known = study == "known"
                context = dict(
                    environment=env, deleted=deleted or "", percent=percent, study=study
                )
                start = len(stores["choices"])
                data = []
                for target in [None] if known else seeds:
                    donors = seeds if known else without(seeds, target)
                    targets = seeds if known else (target,)
                    if detailed and not known:
                        for h in donors:
                            row = manifest[target, h]
                            require(
                                row["environment"] == env
                                and tuple(map(int, row["donors"].split())) == donors
                                and tuple(map(int, row["inner_fit"].split()))
                                == without(donors, h),
                                "fold split",
                            )
                    data.extend(
                        evaluate(
                            lib,
                            donors,
                            targets,
                            percent,
                            known,
                            dict(**context, target=target or "all"),
                            detailed,
                            stores,
                        )
                    )
                summaries(data, stores["choices"][start:], context, detailed, stores)
        print(f"{env}: full study and all 20 policy deletions", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    for key in ("choices", "results"):
        full = [r for r in stores[key] if not r["deleted"]]
        deleted = [r for r in stores[key] if r["deleted"]]
        save(output / f"deletion_{key}.csv", deleted)
        if key == "results":
            for env in P["populations"]:
                save(
                    output / f"{env}.csv", [r for r in full if r["environment"] == env]
                )
        else:
            save(output / "choices.csv", full)
    policy_rows = []
    groups = defaultdict(list)
    for r in stores["predictions"]:
        groups[
            r["environment"], r["percent"], r["study"], r["seed"], r["condition"]
        ].append(r)
    for (env, pct, study, seed, condition), cases in groups.items():
        for rule, t in itertools.product(P["rules"], DEADLINES):
            a = [r["keep"] <= t for r in cases]
            b = [r[rule] <= t for r in cases]
            policy_rows.append(
                dict(
                    environment=env,
                    percent=pct,
                    study=study,
                    seed=seed,
                    condition=condition,
                    rule=rule,
                    deadline=t,
                    n=len(cases),
                    old=sum(a),
                    detected=sum(b),
                    lost=sum(x and not y for x, y in zip(a, b, strict=True)),
                    gained=sum(y and not x for x, y in zip(a, b, strict=True)),
                    restricted_mean=sum(r[rule] for r in cases) / len(cases),
                )
            )
    save(output / "policy_results.csv", policy_rows)
    for key in ("predictions", "frontiers", "source_predictions", "nominal_timing"):
        save(output / (key + ".csv"), stores[key])
    checks.update(
        outer_targets=40,
        masked_replays=2 * len([r for r in stores["choices"] if not r["deleted"]]),
        deletion_choices=len([r for r in stores["choices"] if r["deleted"]]),
        frontiers=len(stores["frontiers"]),
        predictions=len(stores["predictions"]),
    )
    (output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.inputs, args.output)
