"""Rebuild and independently verify the Hopper geometric GLR certificate."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import certificates
import paired_analysis
from verify_paired import verify as verify_paired
from verify_proof import require, rows, synthetic_checks, verify_exports

DIAGNOSTIC_INPUTS = (
    "calibration.csv",
    "divisors.csv",
    "memberships.csv",
    "points.csv",
    "streams.csv",
    "targets.csv",
)
SOURCE = paired_analysis.SOURCE
FITS = (SOURCE, SOURCE + ":scaling_only")


def prepare_inputs(base: Path, inputs: Path) -> None:
    """Obtain the original certificate inputs from the full public pipeline."""
    for name in DIAGNOSTIC_INPUTS:
        shutil.copyfile(base / "diagnostic_inputs" / name, inputs / name)
    shutil.copyfile(
        Path(__file__).with_name("headline_protocol.json"),
        inputs / "headline_protocol.json",
    )

    with (base / "numerical_reference" / "stream_reference.csv").open(
        newline=""
    ) as handle:
        selected = [
            row
            for row in csv.DictReader(handle)
            if row["point_id"] in FITS
            and (row["tuning"] == "True" or row["condition"] == certificates.PRIMARY)
        ]
    identities = {(row["point_id"], row["stream_key"]) for row in selected}
    require(
        len(identities) == len(selected) == 480,
        "Expected 480 distinct fitted decisions",
    )
    for fit in FITS:
        counts = Counter(row["condition"] for row in selected if row["point_id"] == fit)
        require(
            counts
            == {"stable_frozen": 80, "stable_updating": 80, certificates.PRIMARY: 80},
            "Incomplete primary or nominal stream set for " + fit,
        )
    certificates.write_csv(inputs / "historical_full_pair.csv", selected)
    fields = (
        "point_id",
        "stream_key",
        "binary64_fired",
        "binary64_threshold",
        "binary64_delay",
    )
    decisions = [{field: row[field] for field in fields} for row in selected]
    certificates.write_csv(inputs / "historical_decisions.csv.gz", decisions)


def verify(inputs: Path, output: Path) -> dict:
    """Recompute the bounds with bisection independent of the producing engine."""
    results = output / "results"
    paired = output / "paired_results"
    pair = verify_paired(inputs, paired)
    exports = verify_exports(inputs, results)
    primary = {
        row["control"]: [
            int(row[field])
            for field in (
                "denominator",
                "certified_detections",
                "certified_non_detections",
                "uncertified",
            )
        ]
        for row in rows(results / "certificate_summary.csv")
        if row["scope"] == "primary" and row["epsilon"] == "0.001"
    }
    require(
        primary == {"loco": [80, 53, 27, 0], "scaling_only": [80, 62, 18, 0]},
        "Primary decision certificates at ±0.1% differ",
    )
    changes = {
        row["epsilon"]: [
            int(row["certified_preserved_gains"]),
            int(row["certified_preserved_losses"]),
        ]
        for row in rows(results / "paired_certificates.csv")
        if row["scope"] == "primary"
    }
    require(
        changes["0.001"] == [10, 1] and changes["0.01"] == [6, 0],
        "Paired change certificates differ",
    )
    summary = json.loads((results / "certificate_report.json").read_text())
    require(
        summary["resolved_baseline_discrepancies"] == 0
        and summary["primary_baseline_unresolved"] == 0,
        "Zero-tolerance primary fit differs from the recorded detections",
    )
    baseline = rows(results / "baseline_decisions.csv.gz")
    tuning_inference = {}
    for fit, key in zip(
        FITS,
        ("D:GLR:seed_705_rep_1_stable_frozen", "D:GLR:seed_702_rep_0_stable_frozen"),
        strict=True,
    ):
        fit_rows = [row for row in baseline if row["point_id"] == fit]
        unresolved = [
            row for row in fit_rows if row["mathematical_decision"] == "uncertified"
        ]
        require(
            len(unresolved) == 1
            and unresolved[0]["stream_key"] == key
            and unresolved[0]["historical_fired"] == "False",
            "Unresolved tuning identity differs",
        )
        frozen = [
            row
            for row in fit_rows
            if row["scope"] == "tuning" and row["stream_key"].endswith("_stable_frozen")
        ]
        certified_alarms = [
            row["stream_key"]
            for row in frozen
            if row["mathematical_decision"] == "detected"
        ]
        require(
            len(frozen) == 80 and len(certified_alarms) == 2,
            "Frozen cap must be exhausted",
        )
        tuning_inference[fit] = {
            "non_alarm_at_zero": key,
            "two_certified_alarm_ids": sorted(certified_alarms),
        }
    tolerance = json.loads((paired / "loss_tolerance.json").read_text())
    require(
        tolerance["reported_epsilon"] == "0.00306849"
        and tolerance["reported_percent"] == "0.306849",
        "Recorded lost-stream tolerance differs",
    )
    return {
        "point_id": SOURCE,
        "primary_counts_order": [
            "denominator",
            "certified_detected",
            "certified_not_detected",
            "uncertified",
        ],
        "primary_at_0.001": primary,
        "certified_primary_decisions_at_0.001": sum(
            row[1] + row[2] for row in primary.values()
        ),
        "paired_gains_and_losses_by_epsilon": changes,
        "lost_stream": tolerance["stream_key"],
        "observed_loco_first_crossing": 79,
        "sufficient_epsilon": tolerance["reported_epsilon"],
        "sufficient_percent": tolerance["reported_percent"],
        "zero_tolerance_cap_inference": tuning_inference,
        "verified_exports": exports,
        "verified_pair": pair,
        "synthetic_checks": synthetic_checks(),
    }


def run(base: Path, output: Path, verify_only: bool) -> None:
    with tempfile.TemporaryDirectory(prefix="hopper-certificate-") as temporary:
        inputs = Path(temporary)
        prepare_inputs(base, inputs)
        if not verify_only:
            output.mkdir(parents=True, exist_ok=False)
            certificates.run(inputs, output / "results")
            paired_analysis.run(inputs, output / "results", output / "paired_results")
        report = verify(inputs, output)
        receipt = output / "verification.json"
        if verify_only:
            require(
                json.loads(receipt.read_text()) == report,
                "Certificate verification receipt differs",
            )
        else:
            with receipt.open("x") as handle:
                json.dump(report, handle, indent=2, sort_keys=True)
                handle.write("\n")

    certified = report["certified_primary_decisions_at_0.001"]
    print(
        f"Certified {certified} primary decisions at ±0.1% "
        f"and the lost stream through {report['sufficient_percent']}%."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        required=True,
        type=Path,
        help="Generated revision_20260930_r4 directory",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New certificate directory, or an existing one to verify",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Independently verify an existing result",
    )
    args = parser.parse_args()
    run(args.base, args.output, args.verify_only)
