"""Check detection deadlines, refitted alarm caps and nominal results."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction as Q
from pathlib import Path

PRIMARY = "gradual_updating_down"
HOPPER = "D:GLR:geometric:floor_halved:matched6"
LOST_STREAM = "D:GLR:seed_717_rep_2_gradual_updating_down"
SUFFIX = ":scaling_only"
MODES = ("frozen", "updating")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def keyed(rows, key):
    result = {}
    for row in rows:
        k = row[key]
        check(k not in result, f"duplicate {key} {k}")
        result[k] = row
    return result


def put_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def put_json(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True)
        stream.write("\n")


def b64(value):
    return Q(float(value))


def ratio_counts(groups, required):
    """Return the detection ceiling and componentwise least achieved counts."""
    if not required:
        return None, dict.fromkeys(groups, 0)
    u = min(required)
    if u <= 0:
        raise ValueError("required detection impossible at a positive level")
    return u, {g: len(ratios) - bisect_left(ratios, u) for g, ratios in groups.items()}


def two_checkpoint_fit(peaks, tuning):
    """Fit the zero-cap example with unit divisors and separate tuning records."""
    factors = (peaks[1] / max(peaks), peaks[0] / max(peaks))
    level_l = max(x / b for x, b in zip(tuning, factors, strict=True))
    level_s = max(tuning)
    levels = (level_l, level_s)
    thresholds = (tuple(b * level_l for b in factors), (level_s, level_s))
    return levels, thresholds


def check_worked_example():
    peaks = (Q(2), Q(1))
    cases = [
        ((Q(1), Q(2, 5)), (2, 1), ((1, 2), (1, 1))),
        ((Q(1, 10), Q(1)), (1, 1), ((Q(1, 2), 1), (1, 1))),
        ((Q(1), Q(3, 2)), (2, Q(3, 2)), ((1, 2), (Q(3, 2), Q(3, 2)))),
    ]
    results = []
    for tuning, expected_levels, expected_thresholds in cases:
        levels, thresholds = two_checkpoint_fit(peaks, tuning)
        check(
            levels == expected_levels and thresholds == expected_thresholds,
            "Two-checkpoint example levels and thresholds",
        )
        for rule_thresholds in thresholds:
            check(
                all(x <= h for x, h in zip(tuning, rule_thresholds, strict=True)),
                "Two-checkpoint example zero alarms",
            )
        results.append(
            {
                "tuning_maxima": list(map(str, tuning)),
                "theta_L": str(levels[0]),
                "theta_S": str(levels[1]),
                "tau": str(levels[1] / levels[0]),
                "thresholds_L": list(map(str, thresholds[0])),
                "thresholds_S": list(map(str, thresholds[1])),
            }
        )
    changed = (Q(5, 4), Q(7, 4))
    _, interior = two_checkpoint_fit(peaks, cases[-1][0])
    fired = [
        [i for i, (x, h) in enumerate(zip(changed, rule, strict=True), 1) if x > h]
        for rule in interior
    ]
    check(fired == [[1], [2]], "interior case gain and loss identities")
    tied_levels, tied_thresholds = two_checkpoint_fit((Q(2), Q(2)), cases[-1][0])
    check(
        tied_levels[0] == tied_levels[1] and tied_thresholds[0] == tied_thresholds[1],
        "cross-checkpoint maximizing tie",
    )
    return {
        "regimes": results,
        "interior_detected_checkpoints": fired,
        "tied_thresholds": list(map(str, tied_thresholds[0])),
    }


def check_small_panels():
    # Compare with direct enumeration of all feasible positive-level cells.
    # Groups share record 1. Each breakpoint and each open interval is sampled.
    cases = 0
    for a, b, c, u in itertools.product(range(1, 4), repeat=4):
        groups = {"A": sorted((a, b)), "B": sorted((b, c))}
        ceiling, counts = ratio_counts(groups, [Q(u)])
        cuts = sorted({Q(0), Q(a), Q(b), Q(c), ceiling})
        levels = [q for q in cuts if 0 < q < u]
        levels += [(x + y) / 2 for x, y in itertools.pairwise(cuts) if y <= u]
        achieved = [
            {g: sum(x > level for x in xs) for g, xs in groups.items()}
            for level in levels
        ]
        check(
            counts in achieved
            and all(counts[g] == min(v[g] for v in achieved) for g in groups),
            "simultaneous least counts",
        )
        for caps in itertools.product(range(2), repeat=2):
            extra = [max(0, counts[g] - k) for g, k in zip(groups, caps, strict=True)]
            # Test every increased cap vector, including full-size (out-of-range) caps.
            for trial in itertools.product(*(range(k, 3) for k in caps)):
                predicted = all(
                    t >= k + e for t, k, e in zip(trial, caps, extra, strict=True)
                )
                feasible = any(
                    all(v[g] <= t for g, t in zip(groups, trial, strict=True))
                    for v in achieved
                )
                check(
                    predicted == feasible,
                    "minimal increases against direct enumeration",
                )
            check(
                all(
                    k + e < len(groups[g])
                    for g, k, e in zip(groups, caps, extra, strict=True)
                )
                == any(all(v[g] < len(groups[g]) for g in groups) for v in achieved),
                "cap boundary",
            )
        cases += 1
    # The groups share a record of value two. A deadline peak of exactly
    # two does not cross at level two. Every tied nominal ratio counts when
    # the level is reduced sufficiently little to recover that stream.
    groups = {"A": [1, 2, 2], "B": [1, 2, 3]}
    u, tied_counts = ratio_counts(groups, [Q(2)])
    levels = [Q(3, 2), u]
    observed = [
        {g: sum(x > level for x in xs) for g, xs in groups.items()} for level in levels
    ]
    check(tied_counts == observed[0] == {"A": 2, "B": 2}, "ties at retention ceiling")
    check(observed[1] == {"A": 0, "B": 1}, "strict tuning crossing at equality")
    check(ratio_counts({"A": [2, 3]}, [2]) == (2, {"A": 2}), "full-size cap")
    check(ratio_counts({"A": [1, 2]}, []) == (None, {"A": 0}), "empty set")
    for x in (0, -1):
        try:
            ratio_counts({"A": [1, 2]}, [x])
        except ValueError:
            continue
        raise ValueError("nonpositive ceiling accepted")
    return cases, {
        "overlapping_constraints_minimum": tied_counts,
        "alarms_at_strict_ceiling": observed[1],
        "full_size_cap_outside_selector_range": True,
        "empty_set_relaxation": 0,
        "nonpositive_ceiling_rejected": True,
    }


def enclose_root(product, degree, bits=128):
    # Bisect dyadic grid indices and certify the returned endpoints by powers.
    scale = 2**bits
    lo, hi = 0, scale
    n = product.numerator * scale**degree
    d = product.denominator
    while hi**degree * d < n:
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid**degree * d < n:
            lo = mid
        else:
            hi = mid
    a, b = Q(lo, scale), Q(hi, scale)
    check(a > 0 and a**degree <= product <= b**degree, "root enclosure")
    return (b if b**degree == product else a), b


def hopper_cap_refits(primary, required, tuning, frame, enclosures):
    """Compare the supplied-divisor refits with independent rational enclosures."""
    by_mode = {g: [k for k in tuning if frame[k]["mode"] == g] for g in MODES}
    scaled = {
        k: b64(frame[k]["maximum"]) / b64(frame[k]["divisor"])
        for k in set(tuning) | primary
    }
    rows = []
    for frozen, updating in [(2, 1), (5, 2), (4, 2), (5, 1)]:
        caps = {"frozen": frozen, "updating": updating}
        level = max(
            sorted((scaled[k] for k in keys), reverse=True)[caps[g]]
            for g, keys in by_mode.items()
        )
        # Order statistics are monotone in every entry. Selecting each rank
        # on the lower and upper endpoints bounds the exact geometric refit.
        level_bounds = [
            max(
                sorted((enclosures[k][j] for k in keys), reverse=True)[caps[g]]
                for g, keys in by_mode.items()
            )
            for j in (0, 1)
        ]
        detected = {k for k in primary if scaled[k] > level}
        for k in primary:
            low, high = enclosures[k]
            certified = (
                low > level_bounds[1] if k in detected else high <= level_bounds[0]
            )
            check(certified, f"undecided geometric cap refit {(frozen, updating)} {k}")
        lost = required - detected
        expected_losses = set() if (frozen, updating) == (5, 2) else {LOST_STREAM}
        check(
            lost == expected_losses, f"Hopper retained IDs at caps {(frozen, updating)}"
        )
        if (frozen, updating) == (2, 1):
            check(
                len(detected) == 62 and len(detected - required) == 10,
                "Hopper original caps ten gains and one loss",
            )
        rows.append(
            {
                "point": HOPPER,
                "window": 80,
                "frozen_cap": frozen,
                "updating_cap": updating,
                "required": len(required),
                "detected": len(detected),
                "retained": len(required - lost),
                "gained": len(detected - required),
                "lost": len(lost),
                "lost_ids": " ".join(sorted(lost)),
                "frozen_alarms": sum(scaled[k] > level for k in by_mode["frozen"]),
                "updating_alarms": sum(scaled[k] > level for k in by_mode["updating"]),
            }
        )
    return rows


def geo_check(required, tuning, left, right, streams, members):
    # Recompute all target scales directly from the six member maxima.
    bounds = {}
    ratios = {}
    primary = {k for k in left if left[k]["condition"] == PRIMARY}
    for k in sorted(primary | set(tuning)):
        r = left[k]
        div = r["divisor_id"]
        if div not in bounds:
            keys = members[div]
            check(len(keys) == len(set(keys)) == 6, "six distinct geometric members")
            vals = [b64(streams[key]["maximum"]) for key in keys]
            bounds[div] = enclose_root(math.prod(vals), 6)
        low, high = bounds[div]
        maximum = b64(streams[k]["maximum"])
        ratios[k] = maximum / high, maximum / low
    # Recompute the exclusion decisions that define the required set. The
    # largest normalized calibration maximum outside each seed is a separate
    # interval; the tuning selector operates on multiplier ratios.
    seeds = {streams[k]["checkpoint_seed"] for k in tuning}
    calibration_peaks = {}
    for seed in seeds:
        vals = [
            b64(streams[k]["maximum"])
            for k in tuning
            if streams[k]["checkpoint_seed"] == seed
        ]
        check(len(vals) == 8, "eight geometric calibration members")
        lo, hi = enclose_root(math.prod(vals), 8)
        calibration_peaks[seed] = max(vals) / hi, max(vals) / lo
    bases = {}
    for k, row in left.items():
        if k not in tuning and row["condition"] != PRIMARY:
            continue
        seed = row["checkpoint_seed"]
        peers = [pair for c, pair in calibration_peaks.items() if c != seed]
        dl, dh = bounds[row["divisor_id"]]
        bases[k] = dl * max(x[0] for x in peers), dh * max(x[1] for x in peers)
    cutoffs = []
    for mode, cap in zip(MODES, (2, 1), strict=True):
        rs = [
            (
                b64(streams[k]["maximum"]) / bases[k][1],
                b64(streams[k]["maximum"]) / bases[k][0],
            )
            for k in tuning
            if streams[k]["mode"] == mode
        ]
        cutoffs.append(
            tuple(sorted((r[i] for r in rs), reverse=True)[cap] for i in (0, 1))
        )
    ml, mh = (max(c[i] for c in cutoffs) for i in (0, 1))
    for k, (bl, bh) in bases.items():
        if left[k]["condition"] != PRIMARY:
            continue
        m = b64(streams[k]["maximum"])
        check(
            m > bh * mh if k in required else m <= bl * ml,
            "exact geometric required set",
        )
    weak = min(required, key=lambda k: ratios[k][1])
    low, high = ratios[weak]
    check(
        all(ratios[k][0] > high for k in required - {weak}),
        "uniquely identified ceiling",
    )
    alarm_ids = {mode: [] for mode in MODES}
    for k in tuning:
        lower, upper = ratios[k]
        check(upper < low or lower > high, "unresolved ratio versus ceiling")
        if lower > high:
            alarm_ids[streams[k]["mode"]].append(k)
    check(
        weak == LOST_STREAM and int(left[weak]["exact_delay"]) == 79,
        "weakest Hopper stream first crossed at monitoring window 79",
    )
    certificate = dict(
        weakest=weak,
        target_scales=len(bounds),
        calibration_scales=len(calibration_peaks),
        certified_L_primary=80,
        bits=128,
        ceiling_interval=[str(low), str(high)],
        ceiling_approx=float(low),
        certified_alarm_ids={g: sorted(ids) for g, ids in alarm_ids.items()},
        counts={g: len(ids) for g, ids in alarm_ids.items()},
    )
    return certificate, hopper_cap_refits(primary, required, tuning, right, ratios)


def nominal(point, pair, streams, calib_keys, target_map):
    panel = point["panel"]
    fit_id = point["source_point_id"]
    original = {
        k
        for k, s in streams.items()
        if s["panel"] == panel
        and s["statistic"] == "GLR"
        and s["role"] == "original_stable"
    }
    fit_keys = {r["stream_key"] for r in target_map if r["tuning"] == "True"}
    eval_keys = {
        k
        for k, s in streams.items()
        if s["panel"] == panel
        and s["statistic"] == "GLR"
        and s["role"] == "additional_stable"
    }
    check(
        calib_keys == fit_keys == original
        and len(original) == 160
        and len(eval_keys) == 160,
        "pooled fit/calibration/evaluation inventory",
    )

    def ident(k):
        s = streams[k]
        return s["panel"], s["checkpoint_seed"], s["mode"], int(s["replicate"])

    fit_ids, eval_ids = {ident(k) for k in fit_keys}, {ident(k) for k in eval_keys}
    check(
        len(fit_ids) == len(eval_ids) == 160 and fit_ids.isdisjoint(eval_ids),
        "fit/evaluation overlap",
    )
    check(
        {x[3] for x in fit_ids} == set(range(4))
        and {x[3] for x in eval_ids} == set(range(4, 8))
        and {x[:3] for x in fit_ids} == {x[:3] for x in eval_ids},
        "replicate/policy identity",
    )
    rows = []
    for rule, frame in zip(("L", "S"), pair, strict=True):
        by_seed = {}
        for k in fit_keys:
            r = frame[k]
            check(
                b64(r["divisor"]) == 1 and r["tuning"] == "True",
                "pooled threshold assignment",
            )
            h = (b64(r["binary64_threshold"]), Q(r["exact_threshold"]))
            seed = r["checkpoint_seed"]
            check(
                by_seed.setdefault(seed, h) == h, "replicate-dependent pooled threshold"
            )
        for k in sorted(eval_keys):
            s = streams[k]
            h, exact = by_seed[s["checkpoint_seed"]]
            maximum = b64(s["maximum"])
            fired = maximum > h
            check(fired == (maximum > exact), "nominal exact/implemented disagreement")
            rows.append(
                dict(
                    point=fit_id,
                    rule=rule,
                    stream_key=k,
                    mode=s["mode"],
                    threshold=float(h),
                    maximum=float(maximum),
                    alarm=int(fired),
                )
            )
    summary = dict(
        point=fit_id,
        panel=panel,
        caps=point["caps_json"],
        fit_streams=len(fit_ids),
        evaluation_streams=len(eval_ids),
        overlap=len(fit_ids & eval_ids),
    )
    for rule in ("L", "S"):
        for mode in MODES:
            subset = [
                r["alarm"] for r in rows if r["rule"] == rule and r["mode"] == mode
            ]
            check(len(subset) == 80, "nominal denominator")
            summary[rule + "_" + mode] = sum(subset)
    return rows, summary


def check_nominal_table(summaries):
    columns = ("L_frozen", "L_updating", "S_frozen", "S_updating")
    expected = {
        ("D", 4, 2): (1, 2, 1, 2),
        ("D", 2, 1): (1, 1, 1, 1),
        ("D", 0, 0): (0, 0, 0, 0),
        ("E", 4, 1): (4, 1, 4, 1),
        ("E", 2, 0): (1, 0, 0, 0),
        ("E", 0, 0): (0, 0, 0, 0),
    }
    actual = {}
    for row in summaries:
        caps = json.loads(row["caps"])
        key = (row["panel"], caps["frozen"], caps["updating"])
        check(key not in actual, "duplicate nominal evaluation fit")
        actual[key] = tuple(row[column] for column in columns)
    check(actual == expected, "nominal alarm counts for the six fits")


def cap_increase_table(horizons):
    rows = []
    for deadline in horizons:
        if deadline["window"] != 80 or not deadline["lost_ids"]:
            continue
        check(
            deadline["admissible"],
            "endpoint retention exceeds the admissible cap range",
        )
        caps = json.loads(deadline["caps"])
        minimum = json.loads(deadline["minimum_alarms"])
        extra = json.loads(deadline["cap_increases"])
        row = {
            "point": deadline["point"],
            "window": deadline["window"],
            "required": deadline["exclusion_count"],
            "lost_ids": deadline["lost_ids"],
            "constraints": "total" if "total" in caps else "per_mode",
        }
        for g in ("total", *MODES):
            row[g + "_cap"] = caps.get(g, "")
            row[g + "_minimum"] = minimum.get(g, "")
            row[g + "_increase"] = extra.get(g, "")
        rows.append(row)
    total = Counter(r["total_increase"] for r in rows if r["constraints"] == "total")
    pairs = Counter(
        (r["frozen_increase"], r["updating_increase"])
        for r in rows
        if r["constraints"] == "per_mode"
    )
    check(total == {1: 4, 2: 2, 4: 1}, "seven endpoint total-cap increases")
    check(
        pairs == {(0, 1): 3, (1, 0): 2, (0, 2): 1, (1, 1): 1, (3, 1): 1},
        "eight endpoint increases with separate mode caps",
    )
    return rows


def by_deadline(frame, primary, prefixes, pid):
    sets = [set() for _ in range(80)]
    for k in primary:
        r = frame[k]
        exact, impl = Q(r["exact_threshold"]), b64(r["binary64_threshold"])
        delay = int(r["exact_delay"])
        check(
            1 <= delay <= 81 and delay == int(r["binary64_delay"]),
            "archived delay agreement",
        )
        for j, peak in enumerate(prefixes[k]):
            detected = peak > exact
            check(
                detected == (delay <= j + 1) and detected == (peak > impl),
                f"prefix/delay {pid} {k} {j+1}",
            )
            if detected:
                sets[j].add(k)
    return sets


def analyze(root, manifest, output):
    cases, boundary_cases = check_small_panels()
    example = check_worked_example()
    inp, ref = root / "diagnostic_inputs", root / "numerical_reference"
    want = json.loads(manifest.read_text())["outputs"]
    hashes = {}
    for group, folder, names in [
        (
            "diagnostic_inputs",
            inp,
            ["points", "paths", "streams", "memberships", "targets", "calibration"],
        ),
        ("numerical_reference", ref, ["stream_reference"]),
        ("review_analysis", root / "review_results", ["effects"]),
    ]:
        for name in names:
            path = folder / (name + ".csv")
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            check(
                digest == want[group]["files"][path.name]["sha256"],
                f"pinned hash {path}",
            )
            hashes[str(path.relative_to(root))] = digest
    points = keyed(
        (r for r in records(inp / "points.csv") if r["include_control"] == "True"),
        "source_point_id",
    )
    streams = keyed(records(inp / "streams.csv"), "stream_key")
    effects = keyed(records(root / "review_results/effects.csv"), "source_point_id")
    check(
        len(points) == 84 and points.keys() == effects.keys(),
        "84 public comparison points",
    )
    paths = defaultdict(list)
    for row in records(inp / "paths.csv"):
        k = row["stream_key"]
        if streams[k]["condition"] == PRIMARY:
            values = paths[k]
            check(int(row["index"]) == len(values) + 1, "unordered or duplicate window")
            values.append(b64(row["value"]))
    prefixes = {}
    for k, values in paths.items():
        check(
            len(values) == 80 and max(values) == b64(streams[k]["maximum"]),
            "primary path",
        )
        prefixes[k] = list(itertools.accumulate(values, max))
    wanted = set(points) | {k + SUFFIX for k in points}
    fits = defaultdict(dict)
    for r in records(ref / "stream_reference.csv"):
        if r["point_id"] in wanted:
            frame = fits[r["point_id"]]
            check(r["stream_key"] not in frame, "duplicate reference")
            frame[r["stream_key"]] = r
    members = defaultdict(list)
    for r in records(inp / "memberships.csv"):
        members[r["divisor_id"]].append(r["stream_key"])
    targets = defaultdict(list)
    for r in records(inp / "targets.csv"):
        if r["source_point_id"] in points:
            targets[r["source_point_id"]].append(r)
    calibration = defaultdict(set)
    for r in records(inp / "calibration.csv"):
        calibration[r["panel"], r["statistic"], r["calibration"]].add(r["stream_key"])
    horizons, nominal_rows, nominal_summary, occurrences = [], [], [], []
    counts = defaultdict(Counter)
    geo, cap_refits = None, []
    any_deadline_loss, endpoint_loss = set(), set()
    decisions = 0
    for pid, p in points.items():
        left, right = fits[pid], fits[pid + SUFFIX]
        check(left.keys() == right.keys(), "paired identities")
        primary = sorted(k for k in left if streams[k]["condition"] == PRIMARY)
        check(len(primary) == 80, "primary denominator")
        caps = json.loads(p["caps_json"])
        tuning = [k for k in right if right[k]["tuning"] == "True"]
        groups = {
            g: sorted(
                b64(right[k]["maximum"]) / b64(right[k]["divisor"])
                for k in tuning
                if g == "total" or right[k]["mode"] == g
            )
            for g in caps
        }
        check(
            len(tuning) == 160 and sum(map(len, groups.values())) == 160,
            "tuning inventory",
        )
        scale = {k: b64(right[k]["divisor"]) for k in primary}

        lsets, ssets = (
            by_deadline(left, primary, prefixes, pid),
            by_deadline(right, primary, prefixes, pid),
        )
        decisions += 2 * len(primary)
        for w, (required, detected) in enumerate(zip(lsets, ssets, strict=True), 1):
            gains, losses = detected - required, required - detected
            if losses:
                any_deadline_loss.add(pid)
                if w == 80:
                    endpoint_loss.add(pid)
            ratios = [prefixes[k][w - 1] / scale[k] for k in required]
            u, minimum = ratio_counts(groups, ratios)
            extra = {g: max(0, n - caps[g]) for g, n in minimum.items()}
            admissible = all(minimum[g] < len(groups[g]) for g in groups)
            if required:
                for g, xs in groups.items():
                    # Independently refit each allowed rank under exact comparisons.
                    # With cap k, the minimum feasible level is the (k+1)-st highest.
                    first = next(
                        (k for k, y in enumerate(reversed(xs)) if y < u), len(xs)
                    )
                    check(first == minimum[g], "cap inferred by refitting")
            check(
                bool(losses) == any(extra.values()),
                "required set versus cap relaxation",
            )
            category = (
                "mixed"
                if gains and losses
                else "gain_only" if gains else "loss_only" if losses else "unchanged"
            )
            c = counts[w]
            c.update(
                {
                    category: 1,
                    "eligible": bool(required),
                    "with_loss": bool(losses),
                    "losses": len(losses),
                    "required_occurrences": len(required),
                    "prior_at_20_lost": len(lsets[19] & losses),
                }
            )
            horizons.append(
                dict(
                    point=pid,
                    window=w,
                    exclusion_count=len(required),
                    no_exclusion_count=len(detected),
                    required_ids=" ".join(sorted(required)),
                    gained_ids=" ".join(sorted(gains)),
                    lost_ids=" ".join(sorted(losses)),
                    ceiling="" if u is None else str(u),
                    caps=p["caps_json"],
                    minimum_alarms=json.dumps(minimum),
                    cap_increases=json.dumps(extra),
                    admissible=admissible,
                )
            )
            if w == 80:
                e = effects[pid]
                check(
                    gains == set(json.loads(e["primary_gained_ids"]))
                    and losses == set(json.loads(e["primary_lost_ids"])),
                    "archived endpoint identities",
                )
                for k in sorted(losses):
                    s = streams[k]
                    occurrences.append(
                        dict(
                            point=pid,
                            panel=s["panel"],
                            seed=s["checkpoint_seed"],
                            replicate=s["replicate"],
                            statistic=s["statistic"],
                            L_first=left[k]["exact_delay"],
                            S_first=right[k]["exact_delay"],
                        )
                    )
                if pid == HOPPER:
                    geo, cap_refits = geo_check(
                        required, tuning, left, right, streams, members
                    )
                    geo["achieved"] = {
                        rule: {
                            g: sum(
                                f[k]["binary64_fired"] == "True"
                                for k in tuning
                                if f[k]["mode"] == g
                            )
                            for g in MODES
                        }
                        for rule, f in [("L", left), ("S", right)]
                    }
                    check(
                        geo["counts"] == minimum == {"frozen": 5, "updating": 2}
                        and len(required) == 53
                        and geo["achieved"]
                        == {
                            "L": {"frozen": 2, "updating": 0},
                            "S": {"frozen": 2, "updating": 1},
                        },
                        "Hopper geometric counts",
                    )
        if (
            p["calibration"] == "pooled"
            and p["statistic"] == "GLR"
            and p["tuning_role"] == "original_stable"
        ):
            rows, summary = nominal(
                p,
                (left, right),
                streams,
                calibration[p["panel"], "GLR", "pooled"],
                targets[pid],
            )
            nominal_rows.extend(rows)
            nominal_summary.append(summary)
    check(
        decisions == 13440 and len(horizons) == 6720 and len(nominal_summary) == 6,
        "analysis dimensions",
    )
    check(
        (
            counts[20]["eligible"],
            counts[20]["with_loss"],
            counts[80]["eligible"],
            counts[80]["with_loss"],
        )
        == (47, 0, 80, 15),
        "design endpoints",
    )
    check(
        [counts[80][k] for k in ("unchanged", "gain_only", "loss_only", "mixed")]
        == [54, 15, 14, 1],
        "endpoint detection partition",
    )
    trajectories = {(r["panel"], r["seed"], r["replicate"]) for r in occurrences}
    policies = {x[:2] for x in trajectories}
    check(
        (len(occurrences), len(trajectories), len(policies)) == (17, 11, 4),
        "loss identities",
    )
    recovered = any_deadline_loss - endpoint_loss
    timing = {
        "missed_any_deadline": len(any_deadline_loss),
        "recovered_all_by_window_80": len(recovered),
        "missed_window_80": len(endpoint_loss),
    }
    check(
        timing
        == {
            "missed_any_deadline": 42,
            "recovered_all_by_window_80": 27,
            "missed_window_80": 15,
        },
        "configuration timing counts",
    )
    check_nominal_table(nominal_summary)
    increases = cap_increase_table(horizons)
    output.mkdir(parents=True, exist_ok=False)
    put_csv(output / "deadlines.csv", horizons)
    put_csv(
        output / "window_summary.csv",
        [
            {"window": w, **dict.fromkeys(counts[80], 0), **counts[w]}
            for w in range(1, 81)
        ],
    )
    put_csv(output / "loss_occurrences.csv", occurrences)
    put_csv(output / "nominal_decisions.csv", nominal_rows)
    put_csv(output / "nominal_summary.csv", nominal_summary)
    put_csv(output / "cap_increases.csv", increases)
    put_csv(output / "hopper_refits.csv", cap_refits)
    put_json(
        output / "verification.json",
        dict(
            pinned_inputs=hashes,
            configurations=len(points),
            rule_decisions=decisions,
            window_decisions=decisions * 80,
            small_exact_panels=cases,
            deadline_boundary_cases=boundary_cases,
            two_checkpoint_example=example,
            timing=timing,
            recovered_configurations=sorted(recovered),
            endpoints={w: counts[w] for w in (20, 80)},
            physical_trajectories=len(trajectories),
            affected_policies=sorted(policies),
            hopper_geometric=geo,
            nominal_stream_pairs=len(nominal_rows) // 2,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        required=True,
        type=Path,
        help="generated experiments/revision_20260930_r4 directory",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "reports/reproduction_manifest.json",
        help="public reproduction manifest with frozen input hashes",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="new output directory"
    )
    args = parser.parse_args()
    analyze(args.base, args.manifest, args.output)
    print(
        f"Verified 84 configurations, 6,720 deadlines and 24 nominal cells "
        f"in {args.output}"
    )
