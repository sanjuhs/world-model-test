"""Check activity, STA and scoreboard evidence. Write only numeric and text reports."""
import csv
import math
from pathlib import Path
import re
import sys

CORNERS = {"tt": (1.2, 25), "ff": (1.32, -40), "ss": (1.08, 125)}
MODES = ["random", "correlated", "idle"]


def match(pattern, data):
    return re.search(pattern, data, re.M)[1]


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".11g") if isinstance(v, float) else v
                             for k, v in row.items()})


def collect(out):
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    scores, timings, powers, scaling = [], [], [], []
    for mode in MODES:
        vcd = Path(mode + ".vcd").read_text()
        times = re.findall(r"^#(\d+)$", vcd, re.M)
        assert int(times[-1]) - int(times[0]) == 2048 * 4000
        for stage in ("rtl", "gate"):
            log = Path(f"{stage}_{mode}.log").read_text()
            macs = 0 if mode == "idle" else 16384
            assert f"PASS mode={mode} cycles=2048 MACs={macs}" in log
            scores.append(dict(stage=stage, traffic=mode, cycles=2048, MACs=macs,
                               status="PASS"))
    for name in ("synth", "route", "repair", *CORNERS):
        log = Path(name + ".log").read_text()
        if name == "synth":
            log = "=== dot ===" + log.split("=== dot ===")[-1].split("7. Executing")[0]
        # Keep versionless source paths and technology file names out of reports.
        log = re.sub(r"LEF file: .*?, created", "LEF loaded, created", log)
        assert not any(path in log for path in ("/tmp/", "/Users/", "/home/", "/nix/"))
        (logs / (name + ".log")).write_text("\n".join(s.rstrip() for s in log.splitlines()).strip()+"\n")
        if name not in CORNERS:
            continue
        timing, *traces = log.split("ACTIVITY ")
        assert len(traces) == 3
        assert int(match(r"Found (\d+) unannotated drivers", timing)) == len(
            re.findall(r"^ clkload\d+/Y$", timing, re.M))
        assert "Found 0 partially unannotated drivers" in timing
        setup = float(match(r"^worst slack max ([-.\d]+)", timing))
        hold = float(match(r"^worst slack min ([-.\d]+)", timing))
        area = float(match(r"^Design area ([.\d]+)", timing))
        violations = timing.partition("\nmax slew\n")[2].count("(VIOLATED)")
        if not violations:
            violations = timing.partition("\nmax capacitance\n")[2].count("(VIOLATED)")
        ok = int(min(setup, hold) >= 0 and not violations)
        v, t = CORNERS[name]
        base = dict(corner=name, voltage_V=v, temp_C=t, clock_MHz=250, timing_ok=ok)
        timings.append(dict(**base, setup_ns=setup, hold_ns=hold, cell_area_um2=area,
                            slew_cap_pin_violations=violations))
        for trace, mode in zip(traces, MODES):
            assert trace.splitlines()[0] == mode
            count = int(match(r"^vcd\s+(\d+)", trace))
            assert count and int(match(r"^unannotated\s+(\d+)", trace)) == 0
            row = dict(**base, traffic=mode, annotated_pins=count)
            for group in ("Sequential", "Combinational", "Clock", "Total"):
                vals = match(r"^" + group + r"\s+(.+)", trace).split()[:4]
                internal, switching, leakage, power = [float(x)*1000 for x in vals]
                assert abs(internal + switching + leakage - power) < 1e-5
                row[group.lower() + "_mW"] = power
            row.update(internal_mW=internal, switching_mW=switching, leakage_mW=leakage,
                       pJ_MAC=power/2 if ok and mode != "idle" else None)
            powers.append(row)
            if name == "tt" and mode != "idle":
                assert ok
                for tps in (10, 100, 150):
                    demand = 8*tps
                    engines = math.ceil(demand/2)
                    scaling.append(dict(traffic=mode, tokens_s=tps, GMAC_s=demand,
                                        engines=engines, cell_mm2=engines*area/1e6,
                                        compute_mW=engines*power, compute_mJ_token=engines*power/tps))
                print(f"{mode}: {power:.8f} mW or {power/2:.8f} pJ/MAC")
    for name, rows in (("verification", scores), ("timing", timings),
                       ("power", powers), ("scale", scaling)):
        save(out / (name + ".csv"), rows)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
