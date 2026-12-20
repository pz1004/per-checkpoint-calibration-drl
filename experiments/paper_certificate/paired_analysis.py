# Exact source-match literals and report descriptions are intentionally unwrapped.
# ruff: noqa: E501
"""Export both margins for eleven changed primary records and a loss tolerance."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from certificates import Study, certificate, read_csv, write_csv

SOURCE = "D:GLR:geometric:floor_halved:matched6"
LOSS = "D:GLR:seed_717_rep_2_gradual_updating_down"


def run(inputs: Path, results: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    study = Study(inputs)
    rows = read_csv(results / "certificate_records.csv.gz")
    index = {(r["point_id"], r["epsilon"], r["stream_key"]): r for r in rows}
    history = {
        (r["point_id"], r["stream_key"]): r
        for r in read_csv(inputs / "historical_full_pair.csv")
    }
    keys = sorted(
        key
        for (fit, key), row in history.items()
        if fit == SOURCE and row["condition"] == "gradual_updating_down"
    )
    right = SOURCE + ":scaling_only"
    changed = [
        key
        for key in keys
        if history[SOURCE, key]["binary64_fired"]
        != history[right, key]["binary64_fired"]
    ]
    if not (len(changed) == 11):
        raise ValueError("Expected eleven primary detection changes")
    pairs = []
    for key in changed:
        change = "loss" if history[SOURCE, key]["binary64_fired"] == "True" else "gain"
        for eps in study.extension["magnitudes"]:
            a, b = index[SOURCE, eps, key], index[right, eps, key]
            expected = (
                ("detected", "not_detected")
                if change == "loss"
                else ("not_detected", "detected")
            )
            pairs.append(
                dict(
                    stream_key=key,
                    change=change,
                    epsilon=eps,
                    loco_margin_lower=a["margin_lower"],
                    loco_margin_upper=a["margin_upper"],
                    retuned_margin_lower=b["margin_lower"],
                    retuned_margin_upper=b["margin_upper"],
                    loco_certificate=a["certificate"],
                    retuned_certificate=b["certificate"],
                    paired_certified=(a["certificate"], b["certificate"]) == expected,
                    historical_loco_delay=history[SOURCE, key]["binary64_delay"],
                    historical_retuned_delay=history[right, key]["binary64_delay"],
                )
            )
    write_csv(output / "paired_records.csv", pairs)
    fits = {c["point_id"]: study.fit(c, 512) for c in study.configs}
    left_margin, right_margin = (
        fits[SOURCE]["margins"][LOSS],
        fits[right]["margins"][LOSS],
    )

    def sufficient(epsilon: F) -> bool:
        return (
            certificate(left_margin, epsilon, 4) == "detected"
            and certificate(right_margin, epsilon, 2) == "not_detected"
        )

    lower, upper = F(0), F(1, 20)
    if not (sufficient(lower) and not sufficient(upper)):
        raise ValueError("Tolerance bisection failed to bracket its boundary")
    for _ in range(100):
        middle = (lower + upper) / 2
        if sufficient(middle):
            lower = middle
        else:
            upper = middle
    # Floor the sufficient endpoint; never round up toward the strict boundary.
    grid = 10**8
    reported = F((lower * grid).numerator // (lower * grid).denominator, grid)
    if not (reported <= lower and sufficient(reported)):
        raise ValueError("Reported loss tolerance failed direct substitution")
    tolerance = dict(
        stream_key=LOSS,
        root_bits=512,
        iterations=100,
        bisection_sufficient_lower=str(lower),
        bisection_failing_upper=str(upper),
        reported_epsilon=f"{float(reported):.8f}",
        reported_percent=f"{float(100*reported):.6f}",
        rounding="downward to eight decimal places in epsilon",
        loco_margin_lower=str(left_margin.lo),
        loco_margin_upper=str(left_margin.hi),
        retuned_margin_lower=str(right_margin.lo),
        retuned_margin_upper=str(right_margin.hi),
        reverified=True,
        meaning="Conservative sufficient tolerance for this pair of exact mathematical decisions, not a necessary or maximum actual stability tolerance",
    )
    (output / "loss_tolerance.json").write_text(json.dumps(tolerance, indent=2) + "\n")
    summary = {}
    for condition in ("stable_frozen", "stable_updating", "gradual_updating_down"):
        selected = [
            key
            for (fit, key), row in history.items()
            if fit == SOURCE and row["condition"] == condition
        ]
        item = dict(denominator=len(selected))
        for fit, name in [(SOURCE, "loco"), (right, "retuned")]:
            item[name + "_ids"] = sorted(
                key for key in selected if history[fit, key]["binary64_fired"] == "True"
            )
            item[name + "_count"] = len(item[name + "_ids"])
            item[name + "_delay_sum"] = sum(
                int(history[fit, key]["binary64_delay"]) for key in selected
            )
        summary[condition] = item
    if not (summary["gradual_updating_down"]["loco_delay_sum"] == 4467):
        raise ValueError("LOCO first-crossing sum differs")
    if not (summary["gradual_updating_down"]["retuned_delay_sum"] == 4047):
        raise ValueError("No-exclusion first-crossing sum differs")
    summary["loss_mean_delay_contribution"] = str(F(81 - 79, 80))
    (output / "headline_identity.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: tolerance[k]
                for k in ("reported_epsilon", "reported_percent", "reverified")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.results, args.output)
