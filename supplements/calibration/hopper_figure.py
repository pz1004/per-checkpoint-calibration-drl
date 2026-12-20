"""Replay the held-out Hopper fit and one incident for the empirical figure.

Use the extracted compatibility-archive and its requirements-figures.txt.
The plots and CSVs use the baseline score. Scales, thresholds and strict
crossings are evaluated exactly on the archived binary64 peaks before
conversion to float for display.
"""

import argparse
import csv
import os
import sys
from dataclasses import replace
from fractions import Fraction as Q
from pathlib import Path

TARGET, REP = 712, 3
WIDTH, HEIGHT = 120, 99
INK, GREEN, RED, BLUE = "#233240", "#006D63", "#AB421A", "#365F98"
GRAY, LIGHT = "#5E6978", "#D9E1E6"


def knots(lines):
    """Switches of the lower envelope of lines ordered by increasing slope."""
    pieces = []
    for b, a in reversed(lines):
        while pieces:
            left, slope, intercept = pieces[-1]
            switch = (a - intercept) / (slope - b)
            if switch > left:
                break
            pieces.pop()
        pieces.append((switch if pieces else Q(0), b, a))
    return {x for x, b, a in pieces}


def replay():
    from archive_data import MAIN, MODES, POPS, ROLES, archive_paths, contract, sources
    from envelope import supporting_candidates
    from extrema import counts, mandatory, reserved_hull
    from frontier import frontier, winners
    from level_drop import pooled, records
    from minimax import bound, minimax
    from monitor import cross
    from theory import require

    legacy = sources()[0]
    contract(legacy)
    panel = archive_paths(legacy)
    donors = [s for s in POPS["Hopper"] if s != TARGET]
    groups = records(panel, donors)
    require(len(groups) == 2 and all(len(g) == 38 for g in groups), "donor inventory")
    caps = (1, 1)
    B = pooled(groups, caps)
    L = max(y for g in groups for _, y in g)
    lines = supporting_candidates(groups, caps, L)
    delta, alarms = minimax(groups, caps, L, lines)
    require(delta > 0 and B + delta < L, "expected conflict and unclipped upper curve")

    def floor(z):
        return bound(lines, z)

    def upper(z):
        return min(L, floor(z) + delta)

    W, ok = mandatory(groups, caps, upper)
    base = reserved_hull(groups, caps, B)
    high = reserved_hull(groups, caps, L)
    hulls = frontier(groups, caps, L)
    require(ok and winners(hulls) == (delta, {W}) and base == W, "least optimum")
    require(counts(groups, floor) == (1, 3), "unexpected envelope alarm counts")
    require(alarms == caps == counts(groups, high) == counts(groups, W), "alarm counts")
    curves = dict(F=floor, U=upper, W_mm=W, LCM_B0=base, LCM_Lmax=high)

    tuning = []
    for mode, group in zip(MODES, groups, strict=True):
        labels = [(s, r) for s in donors for r in ROLES["tune"]]
        for (s, r), (d, peak) in zip(labels, group, strict=True):
            require(peak == panel[s, mode, r][-1], "record identity")
            tuning.append(
                dict(policy=s, mode=mode, rep=r, scale=float(d), peak=float(peak))
            )

    # Union of all breakpoints, observed scales, held-out query and plotting limits.
    x = sum(Q(panel[TARGET, g, r][-1]) for g in MODES for r in ROLES["scale"]) / 4
    grid = knots(lines) | {d for g in groups for d, _ in g} | {x, Q(1520)}
    for h in (W, high):
        grid.update(d for d, _ in h.vertices)
    heights = []
    for z in sorted(grid):
        require(floor(z) == min(h(z) for h in hulls), "minimum at plotted scale")
        require(floor(z) <= W(z) <= upper(z), "extreme thresholds")
        heights.append(
            dict(
                scale=float(z),
                target=int(z == x),
                **{name: float(h(z)) for name, h in curves.items()},
            )
        )
    require(high(x) == floor(x), "LCM at query")

    # Incident data enter only after every threshold is fixed.
    path = panel[TARGET, MAIN, REP]
    require(len(path) == 80 and path[-1] < B, "incident inventory")
    require(
        [cross(path, h(x)) for h in curves.values()] == [34, 54, 39, 39, 34],
        "strict crossing windows",
    )
    incident = []
    for t, p in enumerate(path, start=1):
        state = ("None", "Higher", "Some", "All")[
            sum(p > h(x) for h in (floor, W, upper))
        ]
        incident.append(
            dict(
                policy=TARGET,
                condition=MAIN,
                rep=REP,
                window=t,
                running_peak=p,
                case=state,
            )
        )
    return tuning, heights, incident


def plot(tuning, heights, incident, out):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.patheffects as effects
    import matplotlib.pyplot as plt
    import pubfig
    from theory import require

    os.environ["SOURCE_DATE_EPOCH"] = "1797724800"  # Stable PDF metadata.
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": GRAY,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.pad": 2.2,
            "ytick.major.pad": 2.2,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 4,
            "pdf.fonttype": 42,
            "path.simplify": False,
        }
    )
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    a = fig.add_axes([0.14, 0.60, 0.84, 0.34])
    b = fig.add_axes([0.14, 0.095, 0.84, 0.335])
    a.set_title("a   Nominal tuning runs from 19 donor policies", loc="left")
    b.set_title("b   Gradual gravity reduction on policy 712", loc="left")
    a.set(
        xlim=(0, 1520),
        ylim=(0, 3150),
        xticks=range(0, 1501, 300),
        yticks=range(0, 3001, 1000),
        xlabel="Mean reference peak",
        ylabel="Tuning peak",
    )
    a.grid(axis="y", color=LIGHT, linewidth=0.4)
    a.set_axisbelow(True)
    (target,) = (r for r in heights if r["target"])
    a.axvline(target["scale"], lw=0.65, color=GRAY, ls=(0, (2, 2)))
    a.text(
        target["scale"] + 15, 2750, "Policy 712", color=GRAY, ha="left", fontsize=7.5
    )

    styles = dict(
        U=(BLUE, (0, (4, 2)), 1.3),
        W_mm=(GREEN, "-", 1.55),
        LCM_Lmax=(RED, (0, (5, 2, 1, 2)), 1.35),
        F=(INK, (0, (1, 2.6)), 1.15),
    )
    labels = dict(
        U=r"$U$",
        W_mm=r"$W_{\rm mm}$ = LCM($B_0$)",
        LCM_Lmax=r"LCM($L_{\max}$)",
        F=r"$F$",
    )
    curves = {}
    for k, (color, ls, lw) in styles.items():
        (curves[k],) = a.plot(
            [r["scale"] for r in heights],
            [r[k] for r in heights],
            color=color,
            ls=ls,
            lw=lw,
            label=labels[k],
        )
    curves["F"].set_path_effects(
        [effects.Stroke(linewidth=2.5, foreground="white"), effects.Normal()]
    )
    samples = []
    for mode, label, marker, face in [
        ("stable_frozen", "Frozen", "o", "white"),
        ("stable_updating", "Updating", "^", GRAY),
    ]:
        data = [r for r in tuning if r["mode"] == mode]
        samples.append(
            a.scatter(
                [r["scale"] for r in data],
                [r["peak"] for r in data],
                s=10,
                edgecolors=INK,
                facecolors=face,
                linewidth=0.55,
                marker=marker,
                zorder=3,
                label=label,
                clip_on=False,
            )
        )
    a.legend(
        handles=[
            samples[0],
            curves["U"],
            curves["F"],
            samples[1],
            curves["W_mm"],
            curves["LCM_Lmax"],
        ],
        loc="center",
        bbox_to_anchor=(0.69, 0.40),
        frameon=True,
        edgecolor="none",
        framealpha=1,
        ncol=2,
        fontsize=7.5,
        labelspacing=0.55,
        columnspacing=0.95,
        handletextpad=0.55,
    )

    b.set(
        xlim=(25, 60),
        ylim=(392, 1390),
        xlabel="Monitoring window",
        ylabel="Running peak",
        xticks=[25, 30, 34, 39, 45, 50, 54, 60],
        yticks=[400, 600, 800, 1000, 1200],
    )
    times = [r["window"] for r in incident]
    peaks = [r["running_peak"] for r in incident]
    for case, shade in zip(
        ("None", "Higher", "Some", "All"),
        ("#F3F5F7", "#E5EAF1", "#F3F5F7", "#E5EAF1"),
        strict=True,
    ):
        windows = [r["window"] for r in incident if r["case"] == case]
        start, end = max(25, min(windows)), max(windows) + 1
        b.axvspan(start, end, color=shade, lw=0)
        b.text(
            (start + min(end, 60)) / 2,
            1320,
            case,
            ha="center",
            va="center",
            fontsize=7.5,
        )
    for k in ("F", "W_mm", "U"):
        color, ls, lw = styles[k]
        b.axhline(target[k], color=color, ls=ls, lw=lw)
        b.text(
            26,
            target[k] + 12,
            labels[k].split(" =")[0],
            color=color,
            fontsize=7.8,
            va="bottom",
        )
        i = next(j for j, value in enumerate(peaks) if value > target[k])
        b.plot(
            times[i],
            peaks[i],
            marker="o",
            ms=4.1,
            mec="white",
            mew=0.6,
            mfc=color,
            zorder=4,
        )
    b.step(times, peaks, where="post", color=INK, lw=1.25)
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    require(
        min(box.xmin, box.ymin) >= 0
        and box.xmax <= WIDTH / 25.4
        and box.ymax <= HEIGHT / 25.4,
        f"artwork outside frame: {box}",
    )
    pubfig.save_figure(
        fig,
        out / "Fig-hopper.pdf",
        width=WIDTH,
        height_mm=HEIGHT,
        spec=replace(pubfig.get_figure_spec("nature"), font_family="DejaVu Sans"),
        trim=False,
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, nargs="?", default=Path("compatibility-archive")
    )
    parser.add_argument("--out", type=Path, default=Path("hopper-figure"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.archive.resolve()))
    data = replay()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in zip(("tuning", "curves", "incident"), data, strict=True):
        with (args.out / (name + ".csv")).open("x", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    plot(*data, args.out)


if __name__ == "__main__":
    main()
