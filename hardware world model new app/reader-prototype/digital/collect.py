"""Summarize OpenROAD/STA reports without copying vendor files, paths or VCDs."""
import csv
from pathlib import Path
import re
import shutil
import sys

CORNERS = {"tt": (1.2, 25), "ff": (1.32, -40), "ss": (1.08, 125)}
RATES = {"full": 6.4, "target": 5.3125, "idle": 0}


def match(text, pattern):
    return re.search(pattern, text, re.M).group(1)


def table(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: format(v, ".10g") if isinstance(v, float) else v for k, v in row.items()})


def parse(log, rc, corner, freq):
    timing, *traces = log.split("ACTIVITY ")
    v, temp = CORNERS[corner]
    base = dict(rc=rc, corner=corner, voltage_V=v, temp_C=temp, MHz=freq)
    row = dict(**base)
    for tag, pattern in (("setup", "worst slack max"), ("hold", "worst slack min"),
                         ("setup_tns", "tns max"), ("hold_tns", "tns min")):
        row[tag + "_ns"] = float(match(timing, "^" + pattern + r"\s+([-0-9.]+)"))
    for label in ("max slew", "max capacitance"):
        chunk = timing.partition("\n" + label + "\n")[2].strip().split("\n\n")[0]
        row[label.replace(" ", "_") + "_pin_violations"] = chunk.count("(VIOLATED)")
    passed = int(row["setup_ns"] >= 0 and row["hold_ns"] >= 0 and
                 row["max_slew_pin_violations"] == row["max_capacitance_pin_violations"] == 0)
    row["passes_reported_checks"] = passed
    powers = []
    if freq == 1000:
        assert len(traces) == 5
        missing = set(re.findall(r"^ (clkload\d+/Y)$", timing, re.M))
        assert len(missing) == int(match(timing, r"Found (\d+) unannotated drivers"))
        assert "Found 0 partially unannotated drivers." in timing
    for trace in traces:
        mode, schedule = trace.splitlines()[0].split("_")
        if schedule == "idle":
            mode = "quiet"
        count = int(match(trace, r"^vcd\s+(\d+)"))
        missing = int(match(trace, r"^unannotated\s+(\d+)"))
        assert count > 0 and missing == 0
        fields = dict(**base, traffic=mode, schedule=schedule, payload_Gbps=RATES[schedule],
                      timing_and_limits_ok=passed, vcd_pins=count, unannotated_pins=missing)
        for kind in ("Sequential", "Combinational", "Clock", "Total"):
            internal, switching, leakage, total = [
                1e3*float(x) for x in match(trace, "^" + kind + r"\s+(.+)$").split()[:4]]
            assert abs(internal + switching + leakage - total) < 1e-5
            fields[kind.lower()+"_mW"] = total
            if kind == "Total":
                fields.update(internal_mW=internal, switching_mW=switching, leakage_mW=leakage,
                              dynamic_mW=internal+switching)
        powers.append(fields)
    for item in powers:
        idle = next(x["total_mW"] for x in powers if x["schedule"] == "idle")
        item["clock_on_idle_mW"] = idle
        item["over_idle_mW"] = item["total_mW"] - idle
        # An infeasible timing corner has only an attempted activity cost.
        rate = item["payload_Gbps"]
        item["pJ_bit"] = item["total_mW"]/rate if passed and rate else None
        item["delta_pJ_bit"] = item["over_idle_mW"]/rate if passed and rate else None
    return row, powers


def write_logs(dest, name):
    data = Path(name).read_text()
    data = re.sub(r"[^\s]+/pdk/", "PDK/", data)
    data = re.sub(r"/\S+/yosys-liberty-scl-cache/", "CACHE/", data)
    data = re.sub(r"/tmp/yosys-liberty-scl-cache/", "CACHE/", data)
    assert not any(x in data for x in ("/Users/", "/home/", "/tmp/", "/nix/store/"))
    (dest / name).write_text("\n".join(x.rstrip() for x in data.splitlines()).strip()+"\n")
    return data


def main(dest):
    logs = dest/"logs"
    logs.mkdir(exist_ok=True, parents=True)
    for name in ("synth", "route", "optimize", "gate", "rtl", "length", "rxcheck"):
        write_logs(logs, name+".log")
    assert "ROUTED 1" in (logs/"optimize.log").read_text()
    assert not Path("drc.rpt").read_text().strip()
    assert Path("gates.v").read_bytes() == Path("routed.v").read_bytes()
    for name in ("layers.csv", "wires.csv", "routing.png"):
        shutil.copyfile(name, dest/name)
    timing, power = [], []
    for rc in ("global", "length"):
        for corner in CORNERS:
            data = write_logs(logs, f"{rc}_{corner}.log")
            t, p = parse(data, rc, corner, 1000)
            timing.append(t)
            power.extend(p)
    timing.append(parse(write_logs(logs, "slow_500.log"), "global", "ss", 500)[0])
    table(dest/"timing.csv", timing)
    table(dest/"power.csv", power)
    verification = []
    for stage, name in [("RTL", "rtl.log"), ("gates", "gate.log")]:
        source = (logs/name).read_text()
        assert source.count("PASS mode=") == (10 if stage == "RTL" else 7)
        for line in source.splitlines():
            if line.startswith("PASS mode="):
                verify = dict(v.split("=") for v in line.split()[1:])
                bits = int(verify["verified_bits"])
                assert bits == (int(verify["received"]) - int(verify["mismatches"])) * 64
                verification.append(dict(stage=stage, **verify,
                                         verified_Gbps=bits / (10*int(verify["slots"]))))
    table(dest/"verification.csv", verification)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
