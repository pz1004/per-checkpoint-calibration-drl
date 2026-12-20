"""Exact-input stability certificates; standard library only, no historical imports.

Binary64 maxima are interpreted as exact rationals. Geometric means are enclosed
by verified dyadic root brackets. All subsequent interval endpoints are rational.
Run with --inputs inputs --output a-new-directory. Never overwrites a result.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path

PRIMARY = "gradual_updating_down"


def read_csv(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    if path.suffix == ".gz":
        # Empty stored filename and fixed mtime make reproduction byte-identical.
        raw = gzip.GzipFile(filename="", fileobj=path.open("xb"), mode="wb", mtime=0)
        handle = io.TextIOWrapper(raw, newline="")
    else:
        handle = path.open("x", newline="")
    with handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def binary64(text: str) -> F:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Maxima must be positive finite binary64 values")
    return F(value)


@dataclass(frozen=True)
class Interval:
    lo: F
    hi: F

    def __post_init__(self) -> None:
        if self.lo <= 0 or self.hi < self.lo:
            raise ValueError("Expected a positive ordered interval")

    @classmethod
    def exact(cls, x: F | int) -> Interval:
        return cls(F(x), F(x))

    def __mul__(self, other: Interval) -> Interval:
        return Interval(self.lo * other.lo, self.hi * other.hi)

    def __truediv__(self, other: Interval) -> Interval:
        return Interval(self.lo / other.hi, self.hi / other.lo)


def maximum(values: list[Interval]) -> Interval:
    if not values:
        raise ValueError("Empty maximum")
    return Interval(max(v.lo for v in values), max(v.hi for v in values))


def order_statistic(values: list[Interval], cap: int) -> Interval:
    if not isinstance(cap, int) or isinstance(cap, bool) or not 0 <= cap < len(values):
        raise ValueError("Invalid cap index")
    return Interval(
        sorted((v.lo for v in values), reverse=True)[cap],
        sorted((v.hi for v in values), reverse=True)[cap],
    )


def integer_root(value: int, degree: int) -> int:
    """Floor of the positive integer root, verified by integer powers."""
    if value < 0 or degree <= 0:
        raise ValueError("Invalid root domain")
    if value < 2:
        return value
    x = 1 << ((value.bit_length() + degree - 1) // degree)
    while True:
        y = ((degree - 1) * x + value // x ** (degree - 1)) // degree
        if y >= x:
            break
        x = y
    while x**degree > value:
        x -= 1
    while (x + 1) ** degree <= value:
        x += 1
    if not (x**degree <= value < (x + 1) ** degree):
        raise ValueError("Integer root failed its power bounds")
    return x


def floor_log2(x: F) -> int:
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < F(2) ** e:
        e -= 1
    return e


def root_interval(product: F, degree: int, bits: int) -> Interval:
    """Relative dyadic grid, at least `bits` significant binary digits.

    With scale s, n=floor((product*s**degree)**(1/degree)). Integer
    arithmetic proves (n/s)**degree <= product < ((n+1)/s)**degree.
    """
    if product <= 0 or degree <= 0 or bits < 2:
        raise ValueError("Invalid root parameters")
    exponent = floor_log2(product) // degree
    scale = F(2) ** (bits - exponent)
    scaled = product * scale**degree
    n = integer_root(scaled.numerator // scaled.denominator, degree)
    lo, hi = F(n) / scale, F(n + 1) / scale
    if lo**degree == product:
        hi = lo
    if not (lo > 0 and lo**degree <= product <= hi**degree):
        raise ValueError("Dyadic enclosure failed its exact power bounds")
    return Interval(lo, hi)


def divisor(values: list[F], family: str, bits: int) -> Interval:
    if not values or any(v <= 0 for v in values):
        raise ValueError("Divisor requires positive members")
    if family == "pooled":
        return Interval.exact(1)
    if family == "arithmetic":
        return Interval.exact(sum(values) / len(values))
    if family == "quantile90":
        ordered = sorted(values)
        position = F(9, 10) * (len(values) - 1)
        left = position.numerator // position.denominator
        weight = position - left
        return Interval.exact(
            (1 - weight) * ordered[left]
            + weight * ordered[min(left + 1, len(values) - 1)]
        )
    if family == "geometric":
        return root_interval(math.prod(values), len(values), bits)
    raise ValueError("Unknown divisor family: " + family)


def exponent(family: str, control: str) -> int:
    if family not in {"pooled", "arithmetic", "geometric", "quantile90"}:
        raise ValueError("Unknown family")
    if control not in {"loco", "scaling_only"}:
        raise ValueError("Unknown rule")
    return (2 if control == "loco" else 1) * (1 if family == "pooled" else 2)


def certificate(margin: Interval, epsilon: F, k: int) -> str:
    if not 0 <= epsilon < 1 or k not in {1, 2, 4}:
        raise ValueError("Invalid epsilon or exponent")
    bound = ((1 + epsilon) / (1 - epsilon)) ** k
    if margin.lo > bound:
        return "detected"
    if margin.hi <= 1 / bound:
        return "not_detected"
    return "uncertified"


def fit_id(source: str, control: str, omit: int | None) -> str:
    if control == "loco" and omit is None:
        return source
    return source + ":" + control + ("" if omit is None else f":omit_{omit}")


class Study:
    def __init__(self, inputs: Path):
        self.inputs = inputs
        self.protocol = json.loads((inputs / "headline_protocol.json").read_text())
        self.extension = self.protocol
        self.streams = {s["stream_key"]: s for s in read_csv(inputs / "streams.csv")}
        self.maxima = {k: binary64(s["maximum"]) for k, s in self.streams.items()}
        self.members: dict[str, list[str]] = defaultdict(list)
        for r in read_csv(inputs / "memberships.csv"):
            self.members[r["divisor_id"]].append(r["stream_key"])
        self.divisors = {d["divisor_id"]: d for d in read_csv(inputs / "divisors.csv")}
        points = {p["source_point_id"]: p for p in read_csv(inputs / "points.csv")}
        targets: dict[str, list[dict]] = defaultdict(list)
        for r in read_csv(inputs / "targets.csv"):
            targets[r["source_point_id"]].append(r)
        calibration = read_csv(inputs / "calibration.csv")
        self.configs = []
        for source in self.protocol["cases"]:
            p = points[source]
            for omit in self.protocol["omissions"][p["panel"]]:
                c = [
                    r
                    for r in calibration
                    if all(r[f] == p[f] for f in ["panel", "statistic", "calibration"])
                    and int(self.streams[r["stream_key"]]["checkpoint_seed"]) != omit
                ]
                t = [
                    r
                    for r in targets[source]
                    if int(self.streams[r["stream_key"]]["checkpoint_seed"]) != omit
                    and (
                        r["tuning"] == "True"
                        or self.streams[r["stream_key"]]["condition"] == PRIMARY
                    )
                ]
                if (
                    len({self.streams[r["stream_key"]]["checkpoint_seed"] for r in c})
                    < 2
                ):
                    raise ValueError("At least two calibration checkpoints required")
                for control in self.protocol["controls"]:
                    self.configs.append(
                        dict(
                            point_id=fit_id(source, control, omit),
                            source=source,
                            panel=p["panel"],
                            statistic=p["statistic"],
                            family=p["calibration"],
                            control=control,
                            omit=omit,
                            caps=json.loads(p["caps_json"]),
                            calibration=c,
                            targets=t,
                        )
                    )
        if len(self.configs) != 2:
            raise ValueError("Expected the two headline fits")

    def fit(self, config: dict, bits: int, factors: dict[str, F] | None = None) -> dict:
        maxima = (
            self.maxima
            if factors is None
            else {k: v * factors.get(k, F(1)) for k, v in self.maxima.items()}
        )
        if any(v <= 0 for v in maxima.values()):
            raise ValueError("Nonpositive perturbed input")
        required = {r["divisor_id"] for r in config["calibration"] + config["targets"]}
        div = {
            key: divisor([maxima[k] for k in self.members[key]], config["family"], bits)
            for key in sorted(required)
        }
        normal = {
            r["stream_key"]: Interval.exact(maxima[r["stream_key"]])
            / div[r["divisor_id"]]
            for r in config["calibration"]
        }
        foreign = {
            self.streams[r["stream_key"]]["checkpoint_seed"]: maximum(
                [
                    v
                    for key, v in normal.items()
                    if self.streams[key]["checkpoint_seed"]
                    != self.streams[r["stream_key"]]["checkpoint_seed"]
                ]
            )
            for r in config["targets"]
        }
        base = {
            r["stream_key"]: div[r["divisor_id"]]
            * (
                foreign[self.streams[r["stream_key"]]["checkpoint_seed"]]
                if config["control"] == "loco"
                else Interval.exact(1)
            )
            for r in config["targets"]
        }
        ratios = {
            key: Interval.exact(maxima[key]) / value for key, value in base.items()
        }
        tuning = [r["stream_key"] for r in config["targets"] if r["tuning"] == "True"]
        cutoffs = [
            order_statistic(
                [
                    ratios[key]
                    for key in tuning
                    if mode == "total" or self.streams[key]["mode"] == mode
                ],
                cap,
            )
            for mode, cap in config["caps"].items()
        ]
        multiplier = maximum(cutoffs)
        thresholds = {key: b * multiplier for key, b in base.items()}
        margins = {
            key: Interval.exact(maxima[key]) / h for key, h in thresholds.items()
        }
        return dict(
            divisors=div,
            foreign=foreign,
            multiplier=multiplier,
            thresholds=thresholds,
            margins=margins,
        )


def run(inputs: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    study = Study(inputs)
    history = {
        (r["point_id"], r["stream_key"]): r
        for r in read_csv(inputs / "historical_decisions.csv.gz")
    }
    epsilons = study.extension["magnitudes"]
    details, summaries, roots, baselines, discrepancies = [], [], [], [], []
    by_fit: dict = {}
    for config in study.configs:
        fits = {}

        def at(bits: int, fits: dict = fits, config: dict = config) -> dict:
            if bits not in fits:
                fits[bits] = study.fit(config, bits)
            return fits[bits]

        k = exponent(config["family"], config["control"])
        base_states = {}
        for eps in epsilons:
            counts: dict[str, Counter] = defaultdict(Counter)
            for t in config["targets"]:
                key = t["stream_key"]
                bits = 128
                state = "uncertified"
                for bits in study.extension["root_bits"]:
                    margin = at(bits)["margins"][key]
                    state = certificate(margin, F(eps), k)
                    if state != "uncertified" or config["family"] != "geometric":
                        break
                scope = (
                    "primary"
                    if study.streams[key]["condition"] == PRIMARY
                    else "tuning"
                )
                counts[scope][state] += 1
                historical = (
                    history[config["point_id"], key]["binary64_fired"] == "True"
                )
                if eps == "0":
                    base_states[key] = state
                    record = dict(
                        point_id=config["point_id"],
                        stream_key=key,
                        scope=scope,
                        mathematical_decision=state,
                        historical_fired=historical,
                        discrepancy=state != "uncertified"
                        and (state == "detected") != historical,
                        bits=bits,
                        margin_lower=str(margin.lo),
                        margin_upper=str(margin.hi),
                    )
                    baselines.append(record)
                    if record["discrepancy"] or state == "uncertified":
                        discrepancies.append(record)
                row = dict(
                    point_id=config["point_id"],
                    epsilon=eps,
                    stream_key=key,
                    scope=scope,
                    exponent=k,
                    certificate=state,
                    root_bits=bits,
                    margin_lower=str(margin.lo),
                    margin_upper=str(margin.hi),
                )
                details.append(row)
                by_fit[config["point_id"], eps, key] = state
            for scope in ["primary", "tuning"]:
                c = counts[scope]
                summaries.append(
                    dict(
                        point_id=config["point_id"],
                        source_point_id=config["source"],
                        panel=config["panel"],
                        family=config["family"],
                        control=config["control"],
                        omitted_checkpoint=""
                        if config["omit"] is None
                        else config["omit"],
                        epsilon=eps,
                        exponent=k,
                        scope=scope,
                        denominator=sum(c.values()),
                        certified_detections=c["detected"],
                        certified_non_detections=c["not_detected"],
                        uncertified=c["uncertified"],
                    )
                )
        for bits, fit in fits.items():
            for key, bound in fit["divisors"].items():
                if config["family"] == "geometric":
                    product = math.prod(study.maxima[s] for s in study.members[key])
                    roots.append(
                        dict(
                            point_id=config["point_id"],
                            divisor_id=key,
                            bits=bits,
                            degree=len(study.members[key]),
                            product=str(product),
                            lower=str(bound.lo),
                            upper=str(bound.hi),
                        )
                    )
        print(
            "Certified", config["point_id"], "root precisions", sorted(fits), flush=True
        )
    paired = []
    for c in study.configs:
        comparisons = []
        if c["control"] == "scaling_only":
            comparisons.append(
                ("correction_removal", fit_id(c["source"], "loco", c["omit"]))
            )
        if c["omit"] is not None:
            comparisons.append(
                ("omission_808", fit_id(c["source"], c["control"], None))
            )
        for operation, left in comparisons:
            for eps in epsilons:
                for scope in ["primary", "tuning"]:
                    gained, lost, base_gains, base_losses = [], [], [], []
                    for t in c["targets"]:
                        key = t["stream_key"]
                        if (study.streams[key]["condition"] == PRIMARY) != (
                            scope == "primary"
                        ):
                            continue
                        a, b = by_fit[left, eps, key], by_fit[c["point_id"], eps, key]
                        a0, b0 = by_fit[left, "0", key], by_fit[c["point_id"], "0", key]
                        if (a0, b0) == ("not_detected", "detected"):
                            base_gains.append(key)
                        if (a0, b0) == ("detected", "not_detected"):
                            base_losses.append(key)
                        if (a, b) == ("not_detected", "detected"):
                            gained.append(key)
                        if (a, b) == ("detected", "not_detected"):
                            lost.append(key)
                    paired.append(
                        dict(
                            operation=operation,
                            original_fit=left,
                            refitted_fit=c["point_id"],
                            epsilon=eps,
                            scope=scope,
                            baseline_resolved_gains=len(base_gains),
                            baseline_resolved_losses=len(base_losses),
                            certified_preserved_gains=len(gained),
                            certified_preserved_losses=len(lost),
                            certified_gain_ids=json.dumps(sorted(gained)),
                            certified_loss_ids=json.dumps(sorted(lost)),
                        )
                    )
    write_csv(output / "certificate_records.csv.gz", details)
    write_csv(output / "certificate_summary.csv", summaries)
    write_csv(output / "root_enclosures.csv.gz", roots)
    write_csv(output / "baseline_decisions.csv.gz", baselines)
    write_csv(output / "baseline_discrepancies.csv", discrepancies)
    write_csv(output / "paired_certificates.csv", paired)
    report = dict(
        fits=len(study.configs),
        magnitudes=len(epsilons),
        fit_magnitude_rows=len(summaries) // 2,
        scoped_summary_rows=len(summaries),
        baseline_records=len(baselines),
        certified_record_rows=len(details),
        resolved_baseline_discrepancies=sum(bool(r["discrepancy"]) for r in baselines),
        unresolved_baseline_records=sum(
            r["mathematical_decision"] == "uncertified" for r in baselines
        ),
        primary_baseline_discrepancies=sum(
            bool(r["discrepancy"]) for r in baselines if r["scope"] == "primary"
        ),
        primary_baseline_unresolved=sum(
            r["mathematical_decision"] == "uncertified"
            for r in baselines
            if r["scope"] == "primary"
        ),
        interpretation=(
            "Exact mathematical detected-set certificates; "
            "uncertified is inconclusive. "
            "No timing or future-probability guarantee."
        ),
        input_hashes={
            name: hashlib.sha256((inputs / name).read_bytes()).hexdigest()
            for name in [
                "streams.csv",
                "memberships.csv",
                "divisors.csv",
                "calibration.csv",
                "targets.csv",
                "points.csv",
                "headline_protocol.json",
                "historical_decisions.csv.gz",
            ]
        },
    )
    (output / "certificate_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in report.items() if k != "input_hashes"}, indent=2)
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.output)
