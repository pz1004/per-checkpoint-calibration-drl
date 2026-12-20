"""Independent exact/interval verification of the R4 stability extension.

Runs adversarial synthetic checks against certificates.py, then independently
reconstructs every exported interval, decision certificate, and paired summary.
The reconstruction uses tuple intervals and root bisection, with no production
fit/root/selector calls. Synthetic fixtures are verification, not experimental
data. Existing reports are not overwritten.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path

import certificates as implementation

PRIMARY = "gradual_updating_down"
Bounds = tuple[F, F]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def rows(path: Path) -> list[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bracket_root(value: F, degree: int, bits: int) -> Bounds:
    """Bisection in an independently normalized rational root bracket."""
    require(value > 0 and degree > 0 and bits >= 2, "root domain")
    lower = F(1)
    while lower**degree > value:
        lower /= 2
    while (2 * lower) ** degree <= value:
        lower *= 2
    upper = 2 * lower
    for _ in range(bits):
        middle = (lower + upper) / 2
        if middle**degree <= value:
            lower = middle
        else:
            upper = middle
    if lower**degree == value:
        upper = lower
    require(
        0 < lower <= upper and lower**degree <= value <= upper**degree,
        "independent root enclosure",
    )
    return lower, upper


def divide(left: Bounds, right: Bounds) -> Bounds:
    require(right[0] > 0, "positive interval denominator")
    return left[0] / right[1], left[1] / right[0]


def multiply(left: Bounds, right: Bounds) -> Bounds:
    return left[0] * right[0], left[1] * right[1]


def independent_divisor(values: list[F], family: str, bits: int) -> Bounds:
    require(bool(values) and all(v > 0 for v in values), "divisor domain")
    if family == "geometric":
        return bracket_root(prod(values), len(values), bits)
    if family == "pooled":
        value = F(1)
    elif family == "arithmetic":
        value = sum(values, F(0)) / len(values)
    elif family == "quantile90":
        ordered = sorted(values)
        position = F(9 * (len(values) - 1), 10)
        index = int(position)
        value = ordered[index] + (position - index) * (
            ordered[min(index + 1, len(values) - 1)] - ordered[index]
        )
    else:
        raise ValueError(family)
    return value, value


def classify(margin: Bounds, epsilon: F, exponent: int) -> str:
    q = (1 + epsilon) / (1 - epsilon)
    if margin[0] > q**exponent:
        return "detected"
    if margin[1] <= q ** (-exponent):
        return "not_detected"
    return "uncertified"


def rejects(operation: Callable[[], object], label: str, counts: Counter) -> None:
    try:
        operation()
    except (ValueError, TypeError, OverflowError):
        counts["invalid_input_rejections"] += 1
        return
    raise AssertionError("Invalid input accepted: " + label)


def toy_fit(values: list[F], family: str, loco: bool) -> tuple[list[F], tuple, tuple]:
    checkpoints = [0, 0, 1, 1, 2, 2, 0, 1, 2]
    constraints = [([0, 2, 4], 1), ([1, 3, 5], 0)]
    divisors = [
        independent_divisor(values[2 * c : 2 * c + 2], family, 128)[0] for c in range(3)
    ]
    normalized = [values[i] / divisors[checkpoints[i]] for i in range(6)]
    foreign = [
        max(normalized[i] for i in range(6) if checkpoints[i] != c) for c in range(3)
    ]
    donors = tuple(
        tuple(
            i for i in range(6) if checkpoints[i] != c and normalized[i] == foreign[c]
        )
        for c in range(3)
    )
    bases = [
        divisors[checkpoints[i]] * (foreign[checkpoints[i]] if loco else 1)
        for i in range(9)
    ]
    ratios = [values[i] / bases[i] for i in range(6)]
    cutoffs = [
        sorted((ratios[i] for i in indices), reverse=True)[cap]
        for indices, cap in constraints
    ]
    multiplier = max(cutoffs)
    boundaries = tuple(
        tuple(i for i in indices if ratios[i] == cutoff)
        for (indices, _), cutoff in zip(constraints, cutoffs, strict=True)
    )
    require(
        all(
            sum(ratios[i] > multiplier for i in indices) <= cap
            for indices, cap in constraints
        ),
        "toy cap feasibility",
    )
    return [values[i] / (bases[i] * multiplier) for i in range(9)], donors, boundaries


def implementation_fixture(
    values: list[F], family: str, loco: bool
) -> tuple[object, dict]:
    study = implementation.Study.__new__(implementation.Study)
    study.maxima = {str(i): value for i, value in enumerate(values)}
    cps = [0, 0, 1, 1, 2, 2, 0, 1, 2]
    study.streams = {
        str(i): dict(
            checkpoint_seed=str(c), mode="frozen" if i % 2 == 0 else "updating"
        )
        for i, c in enumerate(cps)
    }
    study.members = {str(c): [str(2 * c), str(2 * c + 1)] for c in range(3)}
    targets = [
        dict(stream_key=str(i), divisor_id=str(c), tuning=str(i < 6))
        for i, c in enumerate(cps)
    ]
    config = dict(
        family=family,
        control="loco" if loco else "scaling_only",
        calibration=targets[:6],
        targets=targets,
        caps={"frozen": 1, "updating": 0},
    )
    return study, config


def synthetic_checks() -> dict:
    counts: Counter = Counter()
    values = list(map(F, [2, 7, 5, 6, 3, 9, 13, 10, 6]))
    epsilon, q = F(1, 5), F(3, 2)
    for family, loco in product(["pooled", "arithmetic", "quantile90"], [False, True]):
        exponent = (2 if loco else 1) if family == "pooled" else (4 if loco else 2)
        baseline, donors, boundaries = toy_fit(values, family, loco)
        study, config = implementation_fixture(values, family, loco)
        for signs in product([-1, 1], repeat=9):
            perturbed_values = [
                value * (1 + epsilon * sign)
                for value, sign in zip(values, signs, strict=True)
            ]
            perturbed, new_donors, new_boundaries = toy_fit(
                perturbed_values, family, loco
            )
            require(
                all(
                    q ** (-exponent) <= new / old <= q**exponent
                    for old, new in zip(baseline, perturbed, strict=True)
                ),
                "toy perturbation bound",
            )
            actual = study.fit(
                config,
                128,
                {str(i): 1 + epsilon * sign for i, sign in enumerate(signs)},
            )
            require(
                all(
                    actual["margins"][str(i)].lo
                    == value
                    == actual["margins"][str(i)].hi
                    for i, value in enumerate(perturbed)
                ),
                "production vs independent toy margins",
            )
            counts["exact_margin_inequalities"] += 9
            counts["production_toy_margin_comparisons"] += 9
            counts["fit_perturbations"] += 1
            counts["changed_donor_cases"] += new_donors != donors
            counts["changed_boundary_cases"] += new_boundaries != boundaries
        scaled = toy_fit([value * F(13, 11) for value in values], family, loco)[0]
        require(scaled == baseline, "uniform scaling invariance")
        counts["uniform_rescaling_fits"] += 1

    # Perfect-square geometric divisors make this invariance check exact.
    geometric_values = list(map(F, [2, 8, 3, 12, 5, 20, 13, 10, 6]))
    for loco in [False, True]:
        baseline = toy_fit(geometric_values, "geometric", loco)[0]
        study, config = implementation_fixture(geometric_values, "geometric", loco)
        actual = study.fit(config, 128, {str(i): F(5, 4) for i in range(9)})
        require(
            all(
                actual["margins"][str(i)].lo == expected == actual["margins"][str(i)].hi
                for i, expected in enumerate(baseline)
            ),
            "geometric common scaling invariance",
        )
        counts["uniform_rescaling_fits"] += 1

    for family, loco in product(
        ["pooled", "arithmetic", "geometric", "quantile90"], [False, True]
    ):
        expected = (2 if loco else 1) * (1 if family == "pooled" else 2)
        require(
            implementation.exponent(family, "loco" if loco else "scaling_only")
            == expected,
            "four construction exponents",
        )
        counts["construction_exponent_cases"] += 1

    for degree, bits in product([6, 8], [128, 256, 512]):
        for value in [
            F(1),
            F(64),
            F(2, 3),
            F(3, 2),
            F(1, 1 << 4000),
            F(1 << 4000),
            F(17, 29) ** degree,
        ]:
            expected = bracket_root(value, degree, bits)
            actual = implementation.root_interval(value, degree, bits)
            require(
                expected == (actual.lo, actual.hi),
                "independent root bisection agreement",
            )
            require(
                actual.lo**degree <= value <= actual.hi**degree and actual.lo > 0,
                "root powers and positivity",
            )
            counts["geometric_root_enclosures"] += 1
    for degree in [6, 8]:
        for family in ["arithmetic", "quantile90", "geometric"]:
            values_n = list(map(F, range(1, degree + 1)))
            for factors in [
                [F(1)] * degree,
                [F(4, 5), F(6, 5)] * (degree // 2),
                [F(6, 5), F(4, 5)] * (degree // 2),
            ]:
                perturbed = [x * y for x, y in zip(values_n, factors, strict=True)]
                expected = independent_divisor(perturbed, family, 128)
                actual = implementation.divisor(perturbed, family, 128)
                require(expected == (actual.lo, actual.hi), "six/eight-member divisor")
                counts["six_eight_divisor_cases"] += 1

    for exponent in [1, 2, 4]:
        upper, lower = q**exponent, q ** (-exponent)
        endpoints = [
            (upper, "uncertified"),
            (upper + F(1, 10**30), "detected"),
            (lower, "not_detected"),
            (lower + F(1, 10**30), "uncertified"),
        ]
        for value, expected in endpoints:
            require(
                implementation.certificate(
                    implementation.Interval.exact(value), epsilon, exponent
                )
                == expected,
                "strict certificate endpoint",
            )
            counts["strict_certificate_endpoint_cases"] += 1
    for value, expected in [
        (F(1), "not_detected"),
        (F(2), "detected"),
        (F(1, 2), "not_detected"),
    ]:
        require(
            implementation.certificate(implementation.Interval.exact(value), F(0), 4)
            == expected,
            "epsilon zero",
        )
        counts["zero_magnitude_cases"] += 1
    require(
        implementation.certificate(implementation.Interval(F(1, 2), F(2)), F(0), 1)
        == "uncertified",
        "unresolved must remain uncertified",
    )
    counts["deliberately_unresolved_cases"] += 1

    intervals = [implementation.Interval.exact(F(v)) for v in [4, 4, 2, 1]]
    cutoff = implementation.maximum(
        [
            implementation.order_statistic(intervals, 1),
            implementation.order_statistic([intervals[0], intervals[2]], 0),
        ]
    )
    require(cutoff.lo == cutoff.hi == 4, "tied overlapping constraints")
    require(sum(v.lo > cutoff.lo for v in intervals) == 0, "tie means non-alarm")
    counts["tied_overlapping_constraint_cases"] += 1
    # A perturbation may switch which cap constraint controls the multiplier.
    old_groups = [[F(10), F(1)], [F(9), F(2)]]
    new_groups = [[F(8), F(1)], [F(54, 5), F(2)]]
    old_cuts = [
        implementation.order_statistic(
            [implementation.Interval.exact(value) for value in group], 0
        )
        for group in old_groups
    ]
    new_cuts = [
        implementation.order_statistic(
            [implementation.Interval.exact(value) for value in group], 0
        )
        for group in new_groups
    ]
    require(old_cuts[0].lo > old_cuts[1].lo, "original binding constraint")
    require(new_cuts[0].lo < new_cuts[1].lo, "changed binding constraint")
    selector_ratio = (
        implementation.maximum(new_cuts).lo / implementation.maximum(old_cuts).lo
    )
    require(1 / q <= selector_ratio <= q, "switched selector perturbation bound")
    counts["changed_binding_constraint_cases"] += 1
    uncertain = [
        implementation.Interval(F(1), F(3)),
        implementation.Interval(F(2), F(4)),
        implementation.Interval(F(3), F(5)),
    ]
    for cap in range(3):
        bound = implementation.order_statistic(uncertain, cap)
        for endpoint_values in product(*[(r.lo, r.hi) for r in uncertain]):
            value = sorted(endpoint_values, reverse=True)[cap]
            require(bound.lo <= value <= bound.hi, "interval rank enclosure")
            counts["interval_rank_endpoint_cases"] += 1

    for value in ["0", "-1", "nan", "inf", "-inf", "1e10000"]:
        rejects(lambda v=value: implementation.binary64(v), "binary64 " + value, counts)
    require(
        implementation.binary64("0.1") == F(float("0.1")) != F(1, 10),
        "binary64 rational interpretation",
    )
    counts["binary64_input_identity_cases"] += 1
    for cap in [-1, 4, True, F(1), 1.0]:
        rejects(
            lambda c=cap: implementation.order_statistic(intervals, c), "cap", counts
        )
    rejects(lambda: implementation.order_statistic([], 0), "empty tuning set", counts)
    rejects(lambda: implementation.maximum([]), "empty maximum/constraints", counts)
    for members in [[], [F(0)], [F(-1)]]:
        rejects(
            lambda x=members: implementation.divisor(x, "arithmetic", 128),
            "members",
            counts,
        )
    for root_args in [(F(0), 6, 128), (F(-1), 6, 128), (F(1), 0, 128), (F(1), 6, 1)]:
        rejects(
            lambda a=root_args: implementation.root_interval(*a),
            "root parameters",
            counts,
        )
    for bad_epsilon in [F(-1, 10), F(1), F(2)]:
        rejects(
            lambda e=bad_epsilon: implementation.certificate(intervals[0], e, 1),
            "epsilon",
            counts,
        )
    rejects(
        lambda: implementation.certificate(intervals[0], F(0), 3), "exponent", counts
    )
    rejects(lambda: implementation.exponent("invalid", "loco"), "family", counts)
    rejects(lambda: implementation.exponent("pooled", "invalid"), "rule", counts)
    rejects(lambda: implementation.Interval(F(0), F(1)), "zero lower interval", counts)
    rejects(lambda: implementation.Interval(F(2), F(1)), "unordered interval", counts)
    study, config = implementation_fixture(values, "arithmetic", True)
    rejects(lambda: study.fit(config, 128, {"0": F(0)}), "nonpositive factor", counts)
    invalid = dict(config, caps={})
    rejects(lambda: study.fit(invalid, 128), "no constraints", counts)
    invalid = dict(config, calibration=config["calibration"][:2])
    rejects(lambda: study.fit(invalid, 128), "no foreign calibration", counts)
    return dict(counts)


class IndependentStudy:
    """Rebuild inputs and mathematics without production Study or fit calls."""

    def __init__(self, inputs: Path):
        self.streams = {r["stream_key"]: r for r in rows(inputs / "streams.csv")}
        self.maxima = {key: F(float(r["maximum"])) for key, r in self.streams.items()}
        self.members: dict[str, list[str]] = defaultdict(list)
        for r in rows(inputs / "memberships.csv"):
            self.members[r["divisor_id"]].append(r["stream_key"])
        self.divisors = {r["divisor_id"]: r for r in rows(inputs / "divisors.csv")}
        for key, member_ids in self.members.items():
            require(
                len(member_ids)
                == len(set(member_ids))
                == int(self.divisors[key]["membership_count"]),
                "membership identity",
            )
        points = {r["source_point_id"]: r for r in rows(inputs / "points.csv")}
        target_rows = rows(inputs / "targets.csv")
        calibration_rows = rows(inputs / "calibration.csv")
        protocol = json.loads((inputs / "headline_protocol.json").read_text())
        self.extension = json.loads((inputs / "headline_protocol.json").read_text())
        self.configs = {}
        for source in protocol["cases"]:
            point = points[source]
            for omission in protocol["omissions"][point["panel"]]:
                target = [
                    r
                    for r in target_rows
                    if r["source_point_id"] == source
                    and int(self.streams[r["stream_key"]]["checkpoint_seed"])
                    != omission
                    and (
                        r["tuning"] == "True"
                        or self.streams[r["stream_key"]]["condition"] == PRIMARY
                    )
                ]
                calibration = [
                    r
                    for r in calibration_rows
                    if all(
                        r[field] == point[field]
                        for field in ["panel", "statistic", "calibration"]
                    )
                    and int(self.streams[r["stream_key"]]["checkpoint_seed"])
                    != omission
                ]
                for control in protocol["controls"]:
                    fit_id = (
                        source
                        if control == "loco" and omission is None
                        else (
                            source
                            + ":"
                            + control
                            + ("" if omission is None else ":omit_" + str(omission))
                        )
                    )
                    self.configs[fit_id] = dict(
                        source=source,
                        family=point["calibration"],
                        control=control,
                        omission=omission,
                        targets=target,
                        calibration=calibration,
                        caps=json.loads(point["caps_json"]),
                    )
        require(len(self.configs) == 2, "two independent fits")
        self.cache: dict[tuple[str, int], dict] = {}

    def fit(self, fit_id: str, bits: int) -> dict:
        if (fit_id, bits) in self.cache:
            return self.cache[fit_id, bits]
        cfg = self.configs[fit_id]
        required = {r["divisor_id"] for r in cfg["calibration"] + cfg["targets"]}
        divisors = {
            key: independent_divisor(
                [self.maxima[i] for i in self.members[key]], cfg["family"], bits
            )
            for key in required
        }
        calibration = [
            (
                self.streams[r["stream_key"]]["checkpoint_seed"],
                divide((self.maxima[r["stream_key"]],) * 2, divisors[r["divisor_id"]]),
            )
            for r in cfg["calibration"]
        ]
        bases = {}
        for target in cfg["targets"]:
            key = target["stream_key"]
            others = [
                interval
                for checkpoint, interval in calibration
                if checkpoint != self.streams[key]["checkpoint_seed"]
            ]
            foreign = tuple(max(v[index] for v in others) for index in [0, 1])
            bases[key] = multiply(
                divisors[target["divisor_id"]],
                foreign if cfg["control"] == "loco" else (F(1), F(1)),
            )
        ratios = {
            key: divide((self.maxima[key],) * 2, interval)
            for key, interval in bases.items()
        }
        cutoff = []
        for mode, cap in cfg["caps"].items():
            records = [
                ratios[r["stream_key"]]
                for r in cfg["targets"]
                if r["tuning"] == "True"
                and (mode == "total" or self.streams[r["stream_key"]]["mode"] == mode)
            ]
            require(
                isinstance(cap, int)
                and not isinstance(cap, bool)
                and 0 <= cap < len(records),
                "independent cap domain",
            )
            cutoff.append(
                tuple(
                    sorted((r[index] for r in records), reverse=True)[cap]
                    for index in [0, 1]
                )
            )
        selected = tuple(max(r[index] for r in cutoff) for index in [0, 1])
        margins = {
            key: divide((self.maxima[key],) * 2, multiply(interval, selected))
            for key, interval in bases.items()
        }
        result = dict(divisors=divisors, margins=margins)
        self.cache[fit_id, bits] = result
        return result


def verify_exports(inputs: Path, result: Path) -> dict:
    study = IndependentStudy(inputs)
    exported = rows(result / "certificate_records.csv.gz")
    detail = {(r["point_id"], r["epsilon"], r["stream_key"]): r for r in exported}
    require(len(detail) == len(exported), "unique exported certificate identities")
    states, expected_baselines = {}, {}
    summary_counts: dict[tuple, Counter] = defaultdict(Counter)
    history = {
        (r["point_id"], r["stream_key"]): r
        for r in rows(inputs / "historical_decisions.csv.gz")
    }
    counts: Counter = Counter()
    for fit_id, cfg in study.configs.items():
        exponent = {"pooled": 1, "arithmetic": 2, "geometric": 2, "quantile90": 2}[
            cfg["family"]
        ]
        if cfg["control"] == "loco":
            exponent *= 2
        for epsilon in study.extension["magnitudes"]:
            for target in cfg["targets"]:
                key = target["stream_key"]
                for bits in study.extension["root_bits"]:
                    margin = study.fit(fit_id, bits)["margins"][key]
                    state = classify(margin, F(epsilon), exponent)
                    if state != "uncertified" or cfg["family"] != "geometric":
                        break
                row = detail[fit_id, epsilon, key]
                scope = (
                    "primary"
                    if study.streams[key]["condition"] == PRIMARY
                    else "tuning"
                )
                require(
                    (
                        row["certificate"],
                        int(row["root_bits"]),
                        int(row["exponent"]),
                        F(row["margin_lower"]),
                        F(row["margin_upper"]),
                        row["scope"],
                    )
                    == (state, bits, exponent, *margin, scope),
                    "independent certificate " + key,
                )
                states[fit_id, epsilon, key] = state
                summary_counts[fit_id, epsilon, scope][state] += 1
                counts["independent_certificate_records"] += 1
                if epsilon == "0":
                    historical = history[fit_id, key]["binary64_fired"] == "True"
                    discrepancy = (
                        state != "uncertified" and (state == "detected") != historical
                    )
                    expected_baselines[fit_id, key] = dict(
                        state=state,
                        historical=historical,
                        discrepancy=discrepancy,
                        bits=bits,
                        margin=margin,
                        scope=scope,
                    )
        counts["independent_fits"] += 1
    require(len(states) == len(detail), "all exported certificate rows covered")
    summary_rows = rows(result / "certificate_summary.csv")
    require(
        len(summary_rows) == len(summary_counts) == 24,
        "complete fit/magnitude/scope summaries",
    )
    for row in summary_rows:
        c = summary_counts[row["point_id"], row["epsilon"], row["scope"]]
        require(
            tuple(
                int(row[field])
                for field in [
                    "denominator",
                    "certified_detections",
                    "certified_non_detections",
                    "uncertified",
                ]
            )
            == (sum(c.values()), c["detected"], c["not_detected"], c["uncertified"]),
            "summary count reconstruction",
        )
        counts["independent_summary_rows"] += 1
    baseline_rows = rows(result / "baseline_decisions.csv.gz")
    require(len(baseline_rows) == len(expected_baselines), "baseline completeness")
    expected_discrepancy_ids = set()
    for row in baseline_rows:
        key = row["point_id"], row["stream_key"]
        expected = expected_baselines[key]
        require(
            (
                row["mathematical_decision"],
                row["historical_fired"] == "True",
                row["discrepancy"] == "True",
                int(row["bits"]),
                (F(row["margin_lower"]), F(row["margin_upper"])),
                row["scope"],
            )
            == (
                expected["state"],
                expected["historical"],
                expected["discrepancy"],
                expected["bits"],
                expected["margin"],
                expected["scope"],
            ),
            "baseline reconstruction",
        )
        if expected["state"] == "uncertified" or expected["discrepancy"]:
            expected_discrepancy_ids.add(key)
        counts["baseline_records"] += 1
        counts["unresolved_baseline_records"] += expected["state"] == "uncertified"
        counts["resolved_baseline_discrepancies"] += expected["discrepancy"]
    discrepancy_rows = rows(result / "baseline_discrepancies.csv")
    require(
        {(r["point_id"], r["stream_key"]) for r in discrepancy_rows}
        == expected_discrepancy_ids
        and len(discrepancy_rows) == len(expected_discrepancy_ids),
        "discrepancy identity export",
    )
    root_rows = rows(result / "root_enclosures.csv.gz")
    expected_root_keys = {
        (fit_id, key, bits)
        for (fit_id, bits), fit in study.cache.items()
        if study.configs[fit_id]["family"] == "geometric"
        for key in fit["divisors"]
    }
    require(len(root_rows) == len(expected_root_keys), "root export completeness")
    for row in root_rows:
        fit_id, key, bits = row["point_id"], row["divisor_id"], int(row["bits"])
        require((fit_id, key, bits) in expected_root_keys, "root identity")
        expected_root_keys.remove((fit_id, key, bits))
        degree, value = (
            len(study.members[key]),
            prod(study.maxima[i] for i in study.members[key]),
        )
        bounds = F(row["lower"]), F(row["upper"])
        require(
            int(row["degree"]) == degree
            and F(row["product"]) == value
            and bounds == study.fit(fit_id, bits)["divisors"][key]
            and 0 < bounds[0] <= bounds[1]
            and bounds[0] ** degree <= value <= bounds[1] ** degree,
            "exported root power check",
        )
        counts["exported_root_enclosures"] += 1
    require(not expected_root_keys, "all roots covered")
    paired_rows = rows(result / "paired_certificates.csv")
    paired_keys = set()
    for row in paired_rows:
        a, b, epsilon, scope = (
            row["original_fit"],
            row["refitted_fit"],
            row["epsilon"],
            row["scope"],
        )
        identity = row["operation"], a, b, epsilon, scope
        require(identity not in paired_keys, "unique paired identity")
        paired_keys.add(identity)
        gains, losses, base_gains, base_losses = [], [], [], []
        for target in study.configs[b]["targets"]:
            key = target["stream_key"]
            if (study.streams[key]["condition"] == PRIMARY) != (scope == "primary"):
                continue
            pair = states[a, epsilon, key], states[b, epsilon, key]
            baseline = states[a, "0", key], states[b, "0", key]
            if pair == ("not_detected", "detected"):
                gains.append(key)
            if pair == ("detected", "not_detected"):
                losses.append(key)
            if baseline == ("not_detected", "detected"):
                base_gains.append(key)
            if baseline == ("detected", "not_detected"):
                base_losses.append(key)
        require(
            tuple(
                int(row[f])
                for f in [
                    "baseline_resolved_gains",
                    "baseline_resolved_losses",
                    "certified_preserved_gains",
                    "certified_preserved_losses",
                ]
            )
            == (len(base_gains), len(base_losses), len(gains), len(losses))
            and json.loads(row["certified_gain_ids"]) == sorted(gains)
            and json.loads(row["certified_loss_ids"]) == sorted(losses),
            "paired reconstruction",
        )
        require(
            set(gains) <= set(base_gains) and set(losses) <= set(base_losses),
            "preserved paired decision must be certified at baseline",
        )
        counts["independent_paired_rows"] += 1
    require(len(paired_rows) == 12, "complete paired export")
    report = json.loads((result / "certificate_report.json").read_text())
    for key in [
        "baseline_records",
        "resolved_baseline_discrepancies",
        "unresolved_baseline_records",
    ]:
        require(report[key] == counts[key], "report " + key)
    require(
        report["certified_record_rows"] == counts["independent_certificate_records"],
        "report records",
    )
    for name, sha in report["input_hashes"].items():
        require(digest(inputs / name) == sha, "input hash " + name)
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    require(not args.report.exists(), "verification report already exists")
    result = dict(
        status="passed",
        synthetic=synthetic_checks(),
        exports=verify_exports(args.inputs, args.results),
        implementation_sha256=digest(Path(implementation.__file__)),
        verifier_sha256=digest(Path(__file__)),
        input_hashes={
            p.name: digest(p) for p in sorted(args.inputs.iterdir()) if p.is_file()
        },
        result_hashes={
            p.name: digest(p) for p in sorted(args.results.iterdir()) if p.is_file()
        },
        limits=(
            "Mathematical certificates only; no timing or floating-point "
            "execution guarantee."
        ),
    )
    with args.report.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ["input_hashes", "result_hashes"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
