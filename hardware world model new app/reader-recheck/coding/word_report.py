"""Summarize gate-backed word decoder costs without retaining vendor data."""
import csv
from pathlib import Path
import re
import sys


def number(pattern, text):
    return float(re.search(pattern, text, re.M)[1])


def read_runs():
    rows = []
    baseline = {}
    for kind in ("00", "01", "10", "11"):
        synth = Path(f"{kind}.synth").read_text()
        area = number(r"Chip area for module .*: ([0-9.]+)", synth)
        timing, *traces = Path(f"{kind}.log").read_text().split("ACTIVITY ")
        setup = number(r"^worst slack max\s+([-0-9.]+)", timing)
        hold = number(r"^worst slack min\s+([-0-9.]+)", timing)
        assert len(traces) == (4 if kind == "00" else 2)
        for trace in traces:
            tag = trace.splitlines()[0]
            traffic = tag.split("_")[0]
            plane = kind[0] == "1" or tag.endswith("_plane")
            mode = ("plane" if plane else "raw") if kind == "00" else {
                "01": "raw_dbi", "10": "gray_plane", "11": "gray_plane_dbi"}[kind]
            assert "PASS words=256 bits=65536" in Path(f"{kind}_{tag}.check").read_text()
            assert number(r"^unannotated\s+(\d+)", trace) == 0
            pins = int(number(r"^vcd\s+(\d+)", trace))
            vals = re.search(r"^Total\s+(.+)", trace, re.M)[1].split()[:4]
            internal, switching, leakage, total = [float(x)*1000 for x in vals]
            assert abs(internal + switching + leakage - total) < 1e-5
            key = traffic, plane
            if kind == "00":
                baseline[key] = total
            delta = total - baseline[key]
            rows.append(dict(traffic=traffic, mode=mode, decoded_bits=65536,
                             annotated_pins=pins, output_layout="plane" if plane else "raw",
                             cell_um2=area, setup_ns=setup, hold_ns=hold,
                             violations=timing.count("(VIOLATED)"),
                             internal_mW=internal, switching_mW=switching, leakage_mW=leakage,
                             total_mW=total, baseline_mW=baseline[key], delta_mW=delta,
                             incremental_pJ_bit=delta/32))
    return rows


if __name__ == "__main__":
    rows = read_runs()
    with open(sys.argv[1], "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".11g") if isinstance(v, float) else v
                             for k, v in row.items()})
