"""Check that both Python modes reject corrupted tables and decisions."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R4 = Path("experiments/revision_20260930_r4")


def change_cell(path: Path, column: str, value: str, **selection: str) -> None:
    with path.open(newline="") as stream:
        table = csv.DictReader(stream)
        rows = list(table)
        columns = table.fieldnames
    record = next(r for r in rows if all(r[k] == v for k, v in selection.items()))
    if record[column] == value:
        raise ValueError(f"Test fixture already has the replacement value in {column}")
    record[column] = value
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def check(example: Path, reproduction: Path, temp: Path) -> dict:
    if any(
        json.loads((dest / "summary.json").read_text())["status"] != "PASS"
        for dest in (example, reproduction)
    ):
        raise ValueError("Supply successful example and full runs")
    toy = temp / "toy"
    shutil.copytree(example / "results", toy)
    change_cell(
        toy / "stream_decisions.csv",
        "threshold",
        "26.265625",
        stream_key="s11_r0_frozen",
        control_type="loco",
        omitted_checkpoint="",
    )

    certificate = temp / "certificate"
    shutil.copytree(reproduction / "paper/certificate", certificate)
    tolerance = certificate / "paired_results/loss_tolerance.json"
    altered = json.loads(tolerance.read_text())
    altered.update(reported_epsilon="0.00306850", reported_percent="0.306850")
    tolerance.write_text(json.dumps(altered))

    shadow = temp / "public"
    manifest_file = "reports/reproduction_manifest.json"
    manifest = json.loads((ROOT / manifest_file).read_text())
    files = set(manifest["inputs"]) | set(manifest["displayed_outputs"])
    for name in sorted(files | {manifest_file, "scripts/reproduce.py"}):
        dest = shadow / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    change_cell(
        shadow / "reports/paper_cap_increases.csv",
        "total_increase",
        "2",
        point="D:GLR:arithmetic:additional_0",
    )

    cases = {
        "toy_threshold": (
            [ROOT / R4 / "examples/minimal/check_example.py", "--results", toy],
            "incorrect threshold or decision",
        ),
        "published_cap": (
            [shadow / "scripts/reproduce.py", "full", "--output", temp / "full"],
            "Summary table differs from frozen evidence: "
            "reports/paper_cap_increases.csv",
        ),
        "certificate_tolerance": (
            [
                ROOT / "experiments/paper_certificate/reproduce.py",
                "--verify-only",
                "--base",
                reproduction / "worktree" / R4,
                "--output",
                certificate,
            ],
            "Downward-rounded sufficient epsilon differs",
        ),
    }
    failures = {}
    for name, (command, message) in cases.items():
        failures[name] = {}
        for mode in ("0", "1"):
            run = subprocess.run(
                [sys.executable, *command],
                text=True,
                capture_output=True,
                env=dict(os.environ, PYTHONOPTIMIZE=mode, PYTHONDONTWRITEBYTECODE="1"),
            )
            if run.returncode == 0 or message not in run.stderr:
                raise RuntimeError(
                    f"Unexpected outcome for {name} in mode {mode}: {run.stderr}"
                )
            failures[name][f"PYTHONOPTIMIZE={mode}"] = run.returncode
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", type=Path, default=ROOT / "outputs/minimal")
    parser.add_argument(
        "--reproduction", type=Path, default=ROOT / "outputs/reproduction"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        print(
            json.dumps(
                check(
                    args.example.resolve(), args.reproduction.resolve(), Path(directory)
                ),
                indent=2,
            )
        )
