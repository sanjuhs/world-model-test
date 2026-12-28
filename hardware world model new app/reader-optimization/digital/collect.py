"""Extract timing and activity-based power reports. No timing credit on failures."""
from pathlib import Path
import argparse
import csv
import math
import re

HERE = Path(__file__).resolve().parent
WIDTHS = (16, 32, 64)
FIELDS = ("lanes corner voltage_V traffic verified_bits payload_Gbps internal_mW "
          "switching_mW leakage_mW total_mW pJ_bit setup_ns hold_ns violations area_um2 max_slew_violations max_cap_violations").split()


def compact(log):
    if str(Path.home()) + "/" in log:
        raise ValueError("Private paths in solver report")
    return "\n".join(line.rstrip() for line in log.splitlines()).rstrip() + "\n"


def summarize(work, width, logs):
    route = (work / "route.log").read_text()
    for log in ("refine.log", "extra.log"):
        if (work / log).is_file():
            route += (work / log).read_text()
    check = (work / "check.log").read_text()
    synth = (work / "synth.log").read_text()
    area = float(re.findall(r"Design area ([.0-9]+) um", route)[-1])
    if f"Converted {width * 16} FFs." not in synth:
        raise ValueError("Expected all data storage registers gated")
    if "skipped for CTS" in route or not re.search(r"TritonCTS found 11 clock nets", route):
        raise ValueError("Inspect clock tree coverage")
    if "[ERROR" in route or "FATAL" in check:
        raise ValueError("Inspect implementation log")
    bits = 425 * width * 8
    rate = bits / 5120  # bits per ns
    for pattern in ("random", "quantized"):
        msg = f"PASS lanes={width} tag={pattern} slots=512 received=425 verified_bits={bits}"
        if check.count(msg) != 2:
            raise ValueError(f"Missing RTL/gate checks for {width} {pattern}")
    logs.mkdir(exist_ok=True)
    io = (work / "io.log").read_text()
    if io.count("LATEST_NS ") != 4 or "[ERROR" in io:
        raise ValueError("I/O timing report incomplete")
    (logs / f"io_{width}.log").write_text(compact(io))
    start = synth[synth.index("Converted " + str(width * 16) + " FFs."):]
    info = [line for line in start.splitlines() if "ICGX" in line or "Chip area" in line
            or line.startswith(("Converted ", "Yosys "))]
    info += [line for line in route.splitlines()
             if "TritonCTS found" in line or "Design area" in line or "Generating H-Tree topology" in line
             or "WARNING" in line or "ERROR" in line or "worst slack" in line or line.startswith("STEP ")]
    (logs / f"build_{width}.log").write_text(compact("\n".join(info) + "\n" + check))
    for corner, voltage in (("tt", 1.2), ("ss", 1.08)):
        report = (work / (corner + ".log")).read_text()
        if "[ERROR" in report or len(re.findall(r"^unannotated\s+0$", report, re.M)) != 2:
            raise ValueError("OpenROAD errors, private paths or unannotated activity")
        (logs / f"{corner}_{width}.log").write_text(compact(report))
        setup, hold = [float(re.search(r"worst slack " + kind + r" ([-.0-9]+)", report)[1])
                       for kind in ("max", "min")]
        # Only count rows in the two electrical-limit tables, not timing paths.
        limits = report.split("ACTIVITY")[0]
        slew = limits.partition("max slew")[2].partition("max capacitance")[0].count("(VIOLATED)")
        cap = limits.partition("max capacitance")[2].count("(VIOLATED)")
        for pattern in ("random", "quantized"):
            block = report.split("ACTIVITY " + pattern + "\n")[1].split("ACTIVITY")[0]
            values = re.search(r"^Total\s+(.+)$", block, re.M)[1].split()
            internal, switching, leakage, total = [float(x) * 1000 for x in values[:4]]
            if not math.isclose(internal + switching + leakage, total, rel_tol=1e-5):
                raise ValueError("Power components do not sum to total")
            yield [width, corner, voltage, pattern, bits, rate, internal, switching,
                   leakage, total, total / rate, setup, hold, slew + cap, area, slew, cap]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dirs", type=Path, nargs=3, help="16, 32 and 64 lane scratch directories in order")
    args = p.parse_args()
    rows = [row for path, n in zip(args.dirs, WIDTHS) for row in summarize(path, n, HERE / "logs")]
    with (HERE / "results.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for row in rows:
            w.writerow([format(x, ".10g") if isinstance(x, float) else x for x in row])
