"""Independently verify paired records, exact loss tolerance and historical identity."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from verify_proof import IndependentStudy, classify, require, rows


def verify(inputs: Path, paired: Path) -> dict:
    study = IndependentStudy(inputs)
    fits = sorted(study.configs)
    require((len(fits) == 2), "Expected two paired fits")
    history = {
        (r["point_id"], r["stream_key"]): r
        for r in rows(inputs / "historical_full_pair.csv")
    }
    selected = sorted(
        key
        for (fit, key), r in history.items()
        if fit == fits[0] and r["condition"] == "gradual_updating_down"
    )
    gains = {
        k
        for k in selected
        if (
            history[fits[0], k]["binary64_fired"],
            history[fits[1], k]["binary64_fired"],
        )
        == ("False", "True")
    }
    losses = {
        k
        for k in selected
        if (
            history[fits[0], k]["binary64_fired"],
            history[fits[1], k]["binary64_fired"],
        )
        == ("True", "False")
    }
    require(
        (len(gains) == 10 and losses == {"D:GLR:seed_717_rep_2_gradual_updating_down"}),
        "Primary gain/loss identities differ",
    )
    exports = rows(paired / "paired_records.csv")
    require(
        (
            len(exports) == 66
            and {(r["stream_key"], r["epsilon"]) for r in exports}
            == {(k, e) for k in gains | losses for e in study.extension["magnitudes"]}
        ),
        "Paired record keys or count differ",
    )
    for row in exports:
        key, eps = row["stream_key"], F(row["epsilon"])
        states = []
        for fit, prefix, k in zip(fits, ["loco", "retuned"], [4, 2], strict=True):
            for bits in [128, 256, 512]:
                margin = study.fit(fit, bits)["margins"][key]
                state = classify(margin, eps, k)
                if state != "uncertified":
                    break
            require(
                (
                    tuple(
                        F(row[prefix + "_margin_" + side])
                        for side in ["lower", "upper"]
                    )
                    == margin
                ),
                "Paired margin bounds differ",
            )
            require(
                (row[prefix + "_certificate"] == state),
                "Paired certificate state differs",
            )
            require(
                (
                    row["historical_" + prefix + "_delay"]
                    == history[fit, key]["binary64_delay"]
                ),
                "Paired first-crossing window differs",
            )
            states.append(state)
        expected = (
            ["not_detected", "detected"]
            if key in gains
            else ["detected", "not_detected"]
        )
        require(
            ((row["paired_certified"] == "True") == (states == expected)),
            "Paired preservation indicator differs",
        )
        require(
            (row["change"] == ("gain" if key in gains else "loss")),
            "Gain/loss label differs",
        )
    tol = json.loads((paired / "loss_tolerance.json").read_text())
    key = next(iter(losses))
    require(
        tol["stream_key"] == key
        and tol["iterations"] == 100
        and tol["root_bits"] == 512
        and tol["reverified"] is True,
        "Tolerance certificate identity or precision differs",
    )
    bounds = [study.fit(fit, 512)["margins"][key] for fit in fits]
    for prefix, margin in zip(["loco", "retuned"], bounds, strict=True):
        require(
            (
                tuple(F(tol[prefix + "_margin_" + side]) for side in ["lower", "upper"])
                == margin
            ),
            "Lost-stream margin bounds differ",
        )

    def passes(e: F) -> bool:
        q = (1 + e) / (1 - e)
        return bounds[0][0] > q**4 and bounds[1][1] <= 1 / q**2

    lo, hi = F(0), F(1, 20)
    for _ in range(100):
        mid = (hi + lo) / 2
        if passes(mid):
            lo = mid
        else:
            hi = mid
    require(
        (
            lo == F(tol["bisection_sufficient_lower"])
            and hi == F(tol["bisection_failing_upper"])
        ),
        "Bisection bounds differ",
    )
    value = F(tol["reported_epsilon"])
    require(
        (value == F(int(lo * 10**8), 10**8) and passes(value) and not passes(hi)),
        "Downward-rounded sufficient epsilon differs",
    )
    require(
        (F(tol["reported_percent"]) == 100 * value),
        "Reported tolerance percent differs",
    )
    headline = json.loads((paired / "headline_identity.json").read_text())
    for condition in ["stable_frozen", "stable_updating", "gradual_updating_down"]:
        keys = [
            key
            for (fit, key), r in history.items()
            if fit == fits[0] and r["condition"] == condition
        ]
        item = headline[condition]
        require(
            (item["denominator"] == len(keys) == 80), "Unexpected condition denominator"
        )
        for fit, name in zip(fits, ["loco", "retuned"], strict=True):
            ids = sorted(k for k in keys if history[fit, k]["binary64_fired"] == "True")
            require(
                (item[name + "_ids"] == ids and item[name + "_count"] == len(ids)),
                "Detected stream identities or count differ",
            )
            require(
                (
                    item[name + "_delay_sum"]
                    == sum(int(history[fit, k]["binary64_delay"]) for k in keys)
                ),
                "First-crossing sums differ",
            )
    require(
        (
            [headline["stable_frozen"][name + "_count"] for name in ["loco", "retuned"]]
            == [2, 2]
        ),
        "Frozen tuning counts differ",
    )
    require(
        (
            [
                headline["stable_updating"][name + "_count"]
                for name in ["loco", "retuned"]
            ]
            == [0, 1]
        ),
        "Updating tuning counts differ",
    )
    require(
        ([history[fit, key]["binary64_delay"] for fit in fits] == ["79", "81"]),
        "Lost-stream first-crossing windows differ",
    )
    require(
        (F(headline["loss_mean_delay_contribution"]) == F(1, 40)),
        "Lost stream delay contribution differs",
    )
    result = dict(
        status="passed",
        paired_records=66,
        gains=10,
        losses=1,
        tolerance=tol["reported_epsilon"],
        historical_primary_records=160,
        historical_tuning_records=320,
        independent_bisection=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--paired", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    result = verify(a.inputs, a.paired)
    with a.report.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
