"""Estimate one ping-pong SRAM pair at TT, 1.2 V, 25 C. Standard library only."""
import argparse
import csv
from hashlib import sha256
import io
import math
from pathlib import Path
import re
import tarfile

HERE = Path(__file__).resolve().parent
ASSETS = {
    "256x128_m4": "f895ad56880ce9f4610c0ebbe084d86414148a4188717f5498e6e5a157ae9071",
    "512x64_m8_vt2": "0ef4e9d2bc1c4b32401a60110e6c2c3d72e42cb7d7e94d066e23e61f941f3f49",
    "1024x32_m4_vt2": "876bac1e91ab8f789b0cce1a3876971efcd1dd22a26db3263be3fa139154b821",
}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def extract(folder, config):
    name = "ics55_ecos_sram_" + config
    blob = (folder / (name + ".tar.gz")).read_bytes()
    check(sha256(blob).hexdigest() == ASSETS[config], "unrecognized asset")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as package:
        def view(path, suffix):
            return package.extractfile(f"{name}/{path}/{name}{suffix}").read().decode()
        lib = view("lib", "_tt1p2v25cctyp.lib")
        ds = view("doc", ".ds")
        lef = view("lef", ".lef")
    for item, expected in (("voltage_unit", '"1V"'), ("current_unit", '"1mA"'),
                           ("time_unit", '"1ns"'), ("leakage_power_unit", '"1pW"'),
                           ("nom_voltage", "1.2"), ("nom_temperature", "25")):
        value = re.search(item + r'\s*:\s*([^; ]+)', lib)[1]
        check(value == expected, item)
    area = float(re.search(r'area\s*:\s*([\d.]+)', lib)[1])
    w, h = re.search(r'SIZE ([\d.]+) BY ([\d.]+)', lef).groups()
    check(math.isclose(float(w)*float(h), area), "LEF area")
    leaks = dict(re.findall(r'when : "(!?CEB)";\s*value : ([.\d]+);', lib))
    enabled = float(leaks["!CEB"]) / 1e6
    off = float(leaks["CEB"]) / 1e6
    clk = lib.split("pin(CLK)")[1]
    check(re.search(r"Power Type\s*\| TT1P2V25CCTYP", ds), "datasheet column")

    def compare(field, value):
        ds_value = float(re.search(r'\| ' + field + r'\s*\|\s*([\d.]+)', ds)[1])
        check(abs(ds_value - value) <= .000501, f"{config} {field} cross-check")

    compare("DC Leakage", enabled / 1.2)
    compare("Standby Leakage", off / 1.2)
    row = dict(macro=config.split("_")[0], macro_um2=area, enabled_uW=enabled, standby_uW=off)
    for op, signal in (("read", "GWEB"), ("write", "!GWEB")):
        timing, energy = clk.split(f'when : "!MARE & !CEB & {signal}";')[1:]
        periods = [float(x) for seq in re.findall(r'values\("([^"]+)', timing.split(
            "timing()")[0].split("internal_power")[0]) for x in seq.split(",")]
        tables = re.findall(r'values\("([^"]+)', energy.split("internal_power")[0])
        rise, fall = ([float(x) for x in table.split(",")] for table in tables)
        check(len(periods) == 10 and len(set(rise)) == 1 and max(map(abs, fall)) == 0,
              "nonstandard power or timing table")
        compare(op.title()+" Current", rise[0] / 1.2)
        compare("trc" if op == "read" else "twc", periods[0])
        row[op+"_pJ"] = rise[0]
        row[op+"_period_ns"] = max(periods)
    return row


def compute(rows):
    estimates, strips = [], []
    check([r["macro"] for r in rows] == [k.split("_")[0] for k in ASSETS], "macro list")
    for row in rows:
        name = row["macro"]
        words, bits = map(int, name.split("x"))
        read, write = float(row["read_pJ"]), float(row["write_pJ"])
        cycle = max(float(row["read_period_ns"]), float(row["write_period_ns"]))
        check(words*bits == 32768 and 0 < cycle <= 4, "capacity or cycle limit")
        bank_GBs = bits * .250 / 8
        for tile in (2**18, 2**20):
            banks = math.ceil(tile * 4.25 / (words*bits))
            for demand in (51.2, 95.2, 136, 425, 637.5, 665.6):
                parallel = math.ceil(demand / bank_GBs)
                strips.append(dict(macro=name, tile_weights=tile, banks_per_side=banks,
                                   demand_GBs=demand, parallel_banks=parallel,
                                   extra_banks_per_side=max(0, parallel-banks),
                                   min_MHz_at_capacity=1000*demand*8/(banks*bits)))
        # Largest tile. The 340 Gbit/s denominator includes scales once.
        banks = math.ceil(2**20 * 4.25 / (words*bits))
        check(banks == 136 and 2*banks*words*bits/8 == 1114112, "tile geometry")
        energy = (read + write) / bits
        leakage = 2*banks*float(row["enabled_uW"]) / 1000
        dynamic = 340*energy
        estimates.append(dict(macro=name, words=words, bits=bits, banks_per_side=banks,
                              area_mm2=2*banks*float(row["macro_um2"])/1e6,
                              read_pJ=read, write_pJ=write, pair_pJ_bit=energy,
                              leakage_mW=leakage, dynamic_mW=dynamic, total_mW=dynamic+leakage,
                              min_period_ns=cycle, peak_each_GBs=banks*bank_GBs))
    return estimates, strips


def render(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                         for k, v in row.items()})
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="folder of the three pinned releases")
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    data = (render([extract(args.archives, k) for k in ASSETS]) if args.archives
            else (HERE / "inputs.csv").read_text())
    estimates, strips = compute(list(csv.DictReader(io.StringIO(data))))
    for filename, content in (("inputs.csv", data), ("estimates.csv", render(estimates)),
                              ("striping.csv", render(strips))):
        path = HERE / filename
        if args.check:
            check(path.read_text() == content, "stale " + filename)
        elif args.archives or filename != "inputs.csv":
            path.write_text(content)
    print("Verified 3 SRAM configurations and 36 bandwidth cases")
