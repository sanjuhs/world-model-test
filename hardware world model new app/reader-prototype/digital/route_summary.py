"""Measure and plot the reader's OpenROAD detailed routing.

Run: python route_summary.py routed.def outputdir

Input is the OpenROAD DEF 5.8 subset emitted by route.tcl. In regular NETS,
start a new centerline at every ROUTED/NEW clause. Sum |dx|+|dy| in integer
database units, then convert to micrometres. Resolve * from the previous point
in that clause. Count vias and rectangular fill patches separately. Neither
adds centerline length. Ignore endpoint extensions, pin shapes and SPECIALNETS.

Estimate ground capacitance from nominal widths and N551P6M_ecos.lef area
and edge values. The reader's clock rules change spacing only. This proxy
omits coupling, via, patch, pin and end effects. It is not RC extraction.
"""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import re


# MET layer: (nominal width in um, CPERSQDIST in pF/um^2, edge in pF/um)
TECH = {
    "MET1": (0.09, 0.0007630, 0.0000339),
    "MET2": (0.10, 0.0011069, 0.0000391),
    "MET3": (0.10, 0.0011069, 0.0000409),
    "MET4": (0.10, 0.0011069, 0.0000409),
    "MET5": (0.10, 0.0006259, 0.0000344),
}
CAP = {m: w * a + 2 * e for m, (w, a, e) in TECH.items()}
POINT = re.compile(r"\(\s*(-?\d+|\*)\s+(-?\d+|\*)(?:\s+-?\d+)?\s*\)")
PATCH = re.compile(r"RECT\s+\(\s*(?:-?\d+\s+){3}-?\d+\s*\)")
VIA = re.compile(r"MET\d+_MET\d+_VIA\d+_\d+")


def parse(text):
    dbu = int(re.search(r"UNITS DISTANCE MICRONS (\d+)\s*;", text)[1])
    area = re.search(r"DIEAREA\s+([^;]+);", text)[1]
    if len(POINT.findall(area)) != 2 or dbu <= 0:
        raise ValueError("Expected rectangular die and positive DEF unit scale")
    x0, y0, x1, y1 = map(int, re.findall(r"-?\d+", area))
    nets = re.search(r"^NETS (\d+)\s*;(.*?)^END NETS", text, re.M | re.S)
    wires = {}
    geometry = {m: [] for m in TECH}
    vias = patches = 0
    for record in nets[2].strip().split(";"):
        if not record.strip():
            continue
        head, *paths = re.split(r"\+\s+ROUTED\s+|\bNEW\s+", record)
        name = head.split()[1]
        if not paths or name in wires:
            raise ValueError(f"Unrouted or duplicate net {name}")
        lengths = wires[name] = Counter()
        for path in paths:
            layer, rest = path.split(maxsplit=1)
            if layer not in TECH:
                raise ValueError(f"Unknown layer {layer}")
            rest = rest.removeprefix("TAPER ").strip()
            prev = None
            while point := POINT.match(rest):
                xy = tuple(prev[i] if t == "*" and prev else int(t)
                           for i, t in enumerate(point.groups()))
                if not (x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1):
                    raise ValueError(f"{name}: {xy} outside die")
                if prev is not None:
                    dx, dy = abs(xy[0] - prev[0]), abs(xy[1] - prev[1])
                    if dx and dy:
                        raise ValueError(f"{name}: non-Manhattan path")
                    if dx + dy:
                        lengths[layer] += dx + dy
                        geometry[layer].append((prev, xy))
                prev = xy
                rest = rest[point.end():].strip()
            if prev is None:
                raise ValueError(f"Missing coordinates in {path}")
            if VIA.fullmatch(rest):
                vias += 1
            elif PATCH.fullmatch(rest):
                patches += 1
            elif rest:
                raise ValueError(f"Unrecognized geometry in {path}")
    if len(wires) != int(nets[1]) or not wires:
        raise ValueError("DEF NETS count mismatch")
    return dbu, (x0, y0, x1, y1), wires, geometry, vias, patches


def summarize(dbu, wires, geometry):
    rows, layers = [], []
    for name, lengths in sorted(wires.items()):
        cap = sum(lengths[m] * CAP[m] for m in TECH) / dbu
        rows.append([name, sum(lengths.values()) / dbu, cap,
                     *(lengths[m] / dbu for m in TECH)])
    for m, segments in geometry.items():
        distance = sum(abs(x - a) + abs(y - b) for (x, y), (a, b) in segments)
        if distance != sum(net[m] for net in wires.values()):
            raise ValueError(f"Layer and net totals disagree for {m}")
        count = sum(net[m] > 0 for net in wires.values())
        layers.append([m, len(segments), count, distance / dbu, CAP[m], distance / dbu * CAP[m]])
    if not math.isclose(sum(r[2] for r in rows), sum(r[5] for r in layers), rel_tol=1e-11):
        raise ValueError("Layer and net capacitance sums disagree")
    return layers, rows


def save(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            w.writerow(format(v, ".12g") if isinstance(v, float) else v for v in row)


def plot(path, dbu, bounds, wires, geometry, vias, patches, layers):
    from matplotlib.figure import Figure
    from matplotlib.collections import LineCollection
    from matplotlib.ticker import MultipleLocator
    import numpy as np

    ink, muted = "#142940", "#455f76"
    colors = ["#b795ff", "#24c9e7", "#ffb344", "#ff6f8c", "#a7ef74"]
    x0, y0, x1, y1 = (v / dbu for v in bounds)
    fig = Figure(figsize=(12, 7.3), facecolor="white")
    fig.text(.065, .925, "Eight-lane reader  /  Detailed routing", size=22, weight="bold", color=ink)
    fig.text(.065, .873, f"55 nm digital design     •     {x1-x0:g} × {y1-y0:g} µm die     •     "
             f"{len(wires):,} nets     •     {vias:,} vias", size=12, color=muted)
    ax = fig.add_axes([.065, .115, .44, .723], facecolor="#0d2034",
                      xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    for color, segments in zip(colors, geometry.values()):
        if segments:
            ax.add_collection(LineCollection(np.array(segments) / dbu, colors=color,
                                              linewidths=.62, alpha=.88, capstyle="round"))
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.tick_params(colors=muted, labelsize=10)
    ax.set_xlabel("x  (µm)", color=muted, fontsize=11)
    ax.set_ylabel("y  (µm)", color=muted, fontsize=11)
    for spine in ax.spines.values():
        spine.set_edgecolor(ink)

    side = fig.add_axes([.55, .115, .405, .723], xlim=(0, 1), ylim=(0, 1))
    side.axis("off")

    def label(x, y, s, size=12, bold=False, right=False):
        side.text(x, y, s, color=ink if bold else muted, ha="right" if right else "left",
                  va="center", weight="bold" if bold else "normal", fontsize=size)

    total = sum(r[3] for r in layers)
    label(0, .93, f"{total / 1000:.3f} mm", 22, True)
    label(.55, .93, f"{sum(r[5] for r in layers):.3f} pF", 22, True)
    label(0, .859, "Total wire length", 11)
    label(.55, .859, "Estimated ground C", 11)
    side.axhline(.79, color="#cad6df", lw=1)
    label(0, .733, "Layer", 11, True)
    label(.755, .733, "Length (µm)", 11, True, True)
    label(1, .733, "Share", 11, True, True)
    for i, (color, row) in enumerate(zip(colors, layers)):
        y, length = .65 - i * .096, row[3]
        side.scatter(.016, y, s=92, marker="s", color=color)
        label(.063, y, row[0], 11)
        side.barh(y, .31, height=.03, left=.218, color="#edf1f4")
        side.barh(y, .31 * length / max(r[3] for r in layers), height=.03, left=.218, color=color)
        label(.755, y, f"{length:,.1f}", 11, right=True)
        label(1, y, f"{100 * length / total:.1f}%", 11, right=True)
    side.axhline(.185, color="#cad6df", lw=1)
    label(0, .13, "DEF centerlines shown with enlarged strokes.", 10.5)
    label(0, .077, f"Wire length excludes vias and {patches:,} metal patches.", 10.5)
    label(0, .024, "Ground C uses nominal wire widths and LEF values.", 10.5)
    fig.savefig(path, dpi=180)


def self_check():
    fixture = """UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 10000 10000 ) ;
NETS 1 ;
- data[7] ( PIN data[7] ) + ROUTED MET2 ( 5000 3000 0 ) ( * 1000 ) ( 2000 * )
    NEW MET2 ( 2000 1000 ) MET3_MET2_VIA2_0
    NEW MET3 TAPER ( 4000 5000 ) ( 8000 * 0 )
    NEW MET3 ( 8000 5000 ) RECT ( -50 -50 150 50 ) ;
END NETS"""
    dbu, _, nets, geometry, vias, patches = parse(fixture)
    _, rows = summarize(dbu, nets, geometry)
    if (rows[0][1], vias, patches) != (9, 1, 1) or not math.isclose(
            rows[0][2], 5 * .00018889 + 4 * .00019249):
        raise ValueError("DEF geometry or unit check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routed_def", type=Path)
    parser.add_argument("outputdir", type=Path)
    args = parser.parse_args()
    self_check()
    dbu, bounds, wires, geometry, vias, patches = parse(args.routed_def.read_text())
    layers, rows = summarize(dbu, wires, geometry)
    out = args.outputdir
    out.mkdir(exist_ok=True, parents=True)
    save(out / "layers.csv", ["layer", "segments", "nets", "length_um", "pF_per_um", "ground_pF"], layers)
    save(out / "wires.csv", ["net", "length_um", "ground_pF", *(m + "_um" for m in TECH)], rows)
    plot(out / "routing.png", dbu, bounds, wires, geometry, vias, patches, layers)
    print(f"{len(wires)} nets, {vias} vias, {patches} patches, "
          f"{sum(r[3] for r in layers):.3f} um, {sum(r[5] for r in layers):.9f} pF")
