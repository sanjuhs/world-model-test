"""Summarize the zero-delay gate simulation and extracted global-route estimates."""
import csv
from pathlib import Path
import re
import sys
from vectors import CASES

HERE = Path(__file__).resolve().parent


def match(pattern, text):
    return re.search(pattern, text, re.M)[1]


def power_rows(name, folder, mhz):
    checks = folder.parent if name == "pipeline_250" else folder
    for case in CASES:
        assert f"PASS {case} cycles=" in (checks/(case+".check")).read_text()
    for tag in ("random", "quantized", "quiet"):
        assert "VCD cycles=274" in (folder/(tag+".vcdlog")).read_text()
        data = (folder/(tag+".vcd")).read_bytes()
        stamps = re.findall(rb"^#([0-9]+)$", data, re.M)
        assert int(stamps[-1])-int(stamps[0]) == 274 * round(1_000_000 / mhz)
    for corner in (("tt", "ss") if mhz == 250 else ("tt", "ss", "ff")):
        text = (folder / (corner+".log")).read_text()
        timing, *traces = text.split("ACTIVITY ")
        assert len(traces) == 3
        area = int(match(r"^Design area (\d+) um", timing))
        setup = float(match(r"^worst slack max\s+([-0-9.]+)", timing))
        hold = float(match(r"^worst slack min\s+([-0-9.]+)", timing))
        violations = timing.split("DESIGN_RULES")[1].count("(VIOLATED)")
        for trace in traces:
            tag = trace.splitlines()[0]
            active = tag != "quiet"
            gmac = 4096*mhz/137_000 if active else 0
            assert int(match(r"^unannotated\s+(\d+)", trace)) == 0
            pins = int(match(r"^vcd\s+(\d+)", trace))
            def power(key):
                return [float(x)*1000 for x in match(r"^"+key+r"\s+(.+)",trace).split()[:4]]
            internal, switching, leak, total = power("Total")
            seq, comb, clock = (power(k)[3] for k in ("Sequential","Combinational","Clock"))
            assert abs(internal+switching+leak-total)<1e-5
            assert abs(seq+comb+clock-total)<0.001  # independently summed Liberty reports
            yield dict(variant=name, MHz=mhz, corner=corner, activity=tag,
                       area_um2=area, setup_ns=setup, hold_ns=hold, pin_violations=violations,
                       timing_ok=int(setup>=0 and hold>=0 and not violations),
                       annotated_pins=pins, cycles=274, MACs=8192 if active else 0,
                       offered_GMAC_s=gmac, internal_mW=internal, switching_mW=switching,
                       leakage_mW=leak, sequential_mW=seq, comb_mW=comb, clock_mW=clock,
                       total_mW=total, pJ_offered_MAC=total/gmac if active else "")


def save(rows):
    with (HERE/"power.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,".11g") if isinstance(v,float) else v
                             for k,v in row.items()})


if __name__ == "__main__":
    base, pipeline, gated = map(Path, sys.argv[1:])
    paths = [("base",base,500), ("pipeline",pipeline,500), ("gated",gated,500),
             ("pipeline_250",pipeline/"slow",250), ("repaired",pipeline/"repaired",200),
             ("guarded",pipeline/"repaired"/"guarded",2000/11),
             ("third",pipeline/"repaired"/"third",500/3)]
    rows = [row for args in paths for row in power_rows(*args)]
    for corner in ("tt", "ss", "ff"):
        txt = (pipeline/"repaired"/(corner+".guard")).read_text()
        ref = next(r for r in rows if r["variant"]=="guarded" and r["corner"]==corner)
        setup = float(match(r"^worst slack max\s+([-0-9.]+)", txt))
        hold = float(match(r"^worst slack min\s+([-0-9.]+)", txt))
        assert abs(setup + .500 - ref["setup_ns"]) < 1e-5
        assert abs(hold - ref["hold_ns"]) < 1e-5
    save(rows)
