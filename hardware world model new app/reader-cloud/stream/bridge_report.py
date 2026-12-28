"""Condense transient activity, OpenSTA timing and power for the 1:3 handoff."""
import csv
from pathlib import Path
import sys

from collect import HERE, match


def read(name, folder):
    for corner in ("tt","ss","ff"):
        text = (folder/(corner+".log")).read_text()
        timing, *traces = text.split("ACTIVITY ")
        setup = float(match(r"^worst slack max\s+([-0-9.]+)",timing))
        hold = float(match(r"^worst slack min\s+([-0-9.]+)",timing))
        pins = timing.split("DESIGN_RULES")[1].count("(VIOLATED)")
        area = int(match(r"^Design area (\d+) um",timing))
        assert len(traces)==3
        for trace in traces:
            tag = trace.splitlines()[0]
            assert int(match(r"^unannotated\s+(\d+)",trace))==0
            n = int(match(r"^vcd\s+(\d+)",trace))
            internal, switching, leak, total = [float(v)*1000 for v in
                match(r"^Total\s+(.+)",trace).split()[:4]]
            assert abs(internal+switching+leak-total)<1e-5
            yield dict(variant=name,corner=corner,activity=tag,total_mW=total,
                       area_um2=area,setup_ns=setup,hold_ns=hold,pin_violations=pins,
                       timing_ok=int(min(setup,hold)>=0 and not pins),annotated_pins=n,
                       input_cycles=1644 if tag=="quiet" else 822,
                       internal_mW=internal,switching_mW=switching,leakage_mW=leak)


def save_csv(filename, rows):
    with (HERE/filename).open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:format(v,".11g") if isinstance(v,float) else v for k,v in row.items()})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    paths = [("base",root),("repaired",root/"ss_repair"),("reset",root/"ss_repair"/"reset")]
    save_csv("bridge.csv",[r for name,path in paths for r in read(name,path)])
    rows = []
    for corner in ("tt","ss","ff"):
        text = (Path(sys.argv[2])/(corner+".arrival")).read_text()
        def arrival(item):
            return float(match(r"^\s+([0-9.]+)\s+data arrival time",text.split("Path Type: "+item)[1]))
        lo, hi = arrival("min"), arrival("max")
        rows.append(dict(corner=corner,rx_min_ns=lo,rx_max_ns=hi,early_margin_ns=lo-.20,
                         late_margin_ns=.85-hi))
    save_csv("arrival.csv",rows)
