# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Markdown tables and a plot from the output of replay.py.

python report.py out.jsonl              # KV read or computed again, by pressure
python report.py out.jsonl --detail 2   # where the KV was, at one pressure
python report.py out.jsonl --evictor    # runs with a limited storage tier
python report.py out.jsonl --timeline   # one draw over time (replay.py --series)
python report.py out.jsonl --plot a.png # the same as a plot
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def spread(values, digits=0, sign=False):
    """Mean and standard deviation over the draws."""
    values = list(values)
    text = f"{mean(values):{'+' if sign else ''}.{digits}f}"
    return text + (f" ± {stdev(values):.{digits}f}" if len(values) > 1 else "")


def share(row, name):
    """Part of the KV that the returning turns had before, in percent."""
    return 100 * row.get(f"back {name}", 0) / row["back"]


def again(row):
    """Returning KV that is read from storage, or computed again without it."""
    return row.get("back storage", 0) + row.get("back lost", 0)


def change(arm, lru):
    """`again` against LRU in percent, for each draw."""
    pairs = [(arm[draw], lru[draw]) for draw in arm if draw in lru]
    return [100 * (again(a) / again(b) - 1) for a, b in pairs if again(b)]


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("| --- |" + " ---: |" * (len(header) - 1))
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def sweep(cells, load):
    """LRU: share of the KV read or computed again. Other arms: change against LRU."""
    arms = list(dict.fromkeys(arm for _, arm in cells))
    pressures = sorted({pressure for pressure, _ in cells})
    rows = []
    for arm in arms:
        row = [arm]
        for pressure in pressures:
            draws, lru = cells.get((pressure, arm)), cells[pressure, "LRU"]
            if not draws:
                row.append("")
            elif arm == "LRU":
                shares = [100 * again(r) / r["back"] for r in draws.values()]
                row.append(spread(shares) + "%")
            else:
                row.append(spread(change(draws, lru), sign=True) + "%")
        rows.append(row)
    table([load, *map(str, pressures)], rows)


def detail(cells, pressure):
    rows = []
    for (at, arm), draws in cells.items():
        if at != pressure:
            continue
        runs = list(draws.values())
        where = [mean(share(r, t) for r in runs) for t in ("gpu", "cpu", "storage")]
        dropped = [r for r in runs if r.get("dropped")]
        back = [100 * r.get("dropped, read again", 0) / r["dropped"] for r in dropped]
        again = f"{mean(back):.0f}%" if back else ""
        flips = mean(r["gate changes"] for r in runs)
        rows.append(
            [arm, *(f"{w:.0f}%" for w in where), again, f"{flips:.0f}" if flips else ""]
        )
    header = ["GPU", "CPU", "Storage", "Dropped, then read again", "Gate changes"]
    table(["Arm", *header], rows)


def evictor(rows):
    """Deleted files, what they cost and how often a time stamp is written."""
    groups = defaultdict(list)
    for r in rows:
        also = " and ".join(tier.upper() for tier in r["renew_on"])
        on = f"storage{' and ' + also if also else ''}"
        groups[r["renew"], on, r["order"]].append(r)
    out = []
    for (renew, on, order), runs in groups.items():
        lost = [100 * r["back lost"] / r["prompt"] for r in runs]
        needed = [100 * r["deleted, missed"] / r["files deleted"] for r in runs]
        on_cpu = [
            100 * r["files deleted, copy on CPU"] / r["files deleted"] for r in runs
        ]
        stamps = [r["files renewed"] / r["seconds"] for r in runs]
        out.append(
            [f"{renew:g} min", on, order, spread(needed, 1) + "%",
             spread(on_cpu, 1) + "%", spread(lost, 2) + "%", spread(stamps, 2)]
        )  # fmt: skip
    table(
        ["Stamp renewed at most every", "On a hit in", "Deletion order",
         "Deleted files that a turn needed", "Deleted while on the CPU tier",
         "Prompt tokens computed again", "Stamps per second"],
        out,
    )  # fmt: skip


def timeline(rows, minutes=10):
    """Fill level, gate and storage reads of the first draw."""
    first = min(r["draw"] for r in rows)
    runs = {r["arm"]: r["series"] for r in rows if r["draw"] == first}
    step = minutes * 60
    ends = sorted({(at // step + 1) * minutes for at, *_ in next(iter(runs.values()))})
    out = []
    for arm, series in runs.items():
        fills, reads, before = [], [], 0
        for end in ends:
            part = [s for s in series if (end - minutes) * 60 <= s[0] < end * 60]
            seen = [100 * s[1] for s in part]
            fills.append(f"{min(seen):.0f}-{max(seen):.0f}%")
            reads.append(str(part[-1][3] - before))
            before = part[-1][3]
        out += [[f"{arm}: fill", *fills], [f"{arm}: chunks read", *reads]]
    table(["Until minute", *(f"{end:g}" for end in ends)], out)


def plot(cells, path, title):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    figure, axes = pyplot.subplots(figsize=(7.5, 4.5))
    lines = defaultdict(list)
    for (pressure, arm), draws in cells.items():
        values = [100 * again(r) / r["back"] for r in draws.values()]
        lines[arm].append((pressure, mean(values)))
    for arm, points in lines.items():
        axes.plot(*zip(*sorted(points)), marker="o", label=arm, linewidth=2)
    axes.set_xlabel("parked KV / CPU tier")
    axes.set_ylabel("returning KV read from storage or computed again, %")
    axes.set_title(title)
    axes.legend(fontsize=8, frameon=False)
    axes.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("files", nargs="+")
    parser.add_argument("--detail", type=float, metavar="PRESSURE")
    parser.add_argument("--evictor", action="store_true")
    parser.add_argument("--timeline", action="store_true")
    parser.add_argument("--plot", metavar="PNG")
    args = parser.parse_args()
    lines = [
        line for name in args.files for line in Path(name).read_text().splitlines()
    ]
    rows = [json.loads(line) for line in lines]
    if args.evictor:
        return evictor(rows)
    if args.timeline:
        return timeline(rows)
    groups, loads = defaultdict(lambda: defaultdict(dict)), {}
    for r in rows:
        name = f"{r['trace']}, CPU tier {r['cpu_over_gpu']:g} times the GPU cache"
        if r["background"]:
            name += f", {r['background']:g} one-off prompts per turn"
        if r["pauses"] != [1, 1]:
            name += ", pauses x {:g} after tools and x {:g} after answers".format(
                *r["pauses"]
            )
        if developers := r["developers"]:  # the tier has the same size in every draw
            loads[name] = "Developers"
        groups[name][developers or r["pressure"], r["arm"]][r["draw"]] = r
    for name, cells in groups.items():
        print(f"{name}\n")
        if args.plot:
            plot(cells, args.plot, name)
        elif args.detail:
            detail(cells, args.detail)
        else:
            sweep(cells, loads.get(name, "Parked KV / CPU tier"))


if __name__ == "__main__":
    main()
