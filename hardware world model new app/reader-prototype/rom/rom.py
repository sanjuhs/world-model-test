"""Evaluate one 55 nm ROM macro. Use --archive for optional source verification."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import re
import tarfile

HERE = Path(__file__).resolve().parent
NAME = "ics55_ecos_rom_2048x64_m8_b1"
DIGEST = "2d356aa1a8840cb84d69c5a77e66f2159422ed6b916eeb7263b34ab1e61f1ce6"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def matched(pattern, text):
    found = re.search(pattern, text)
    check(found, f"Missing field {pattern}")
    return found[1]


def flat_table(block, name):
    text = matched(name + r'\([^)]*\)\s*\{\s*values\("([^"]+)"', block)
    values = [float(x) for x in text.split(",")]
    check(len(values) == 5 and len(set(values)) == 1, "expected constant slew table")
    return values[0]


def extract(archive):
    # Read only the needed text from the pinned package. Never unpack files.
    data = archive.read_bytes()
    check(hashlib.sha256(data).hexdigest() == DIGEST, "Unexpected release digest")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as package:
        def read(name):
            return package.extractfile(f"{NAME}/{name}").read().decode("ascii")

        ds = read(f"doc/{NAME}.ds")
        lef = read(f"lef/{NAME}.lef")
        w, h = map(float, re.search(r"SIZE ([.\d]+) BY ([.\d]+)", lef).groups())

        def cells(label):
            row = matched(r"[|I] " + re.escape(label) + r"\s*\|([^\n]*)", ds)
            return [s.strip() for s in row.split("|")[:8]]

        for i, corner in enumerate(cells("Power Type")):
            lib = read(f"lib/{NAME}_{corner.lower()}.lib")
            for unit, expected in (("voltage", "1V"), ("current", "1mA"),
                                   ("time", "1ns"), ("leakage_power", "1pW")):
                check(matched(unit + r'_unit\s*:\s*"([^"]+)"', lib) == expected, unit)
            check("word_width : 64" in lib and "address_width : 11" in lib, "geometry")
            area = float(matched(r"area\s*:\s*([.\d]+)", lib))
            check(math.isclose(w * h, area), "LEF and Liberty area mismatch")
            voltage = float(matched(r"nom_voltage\s*:\s*([.\d]+)", lib))
            clk = lib.split("pin(CLK) {")[1]
            active = clk.split("internal_power () {")[1]
            check('when : "!MARE & !CEB"' in active, "default read condition")
            event = flat_table(active, "rise_power") + flat_table(active, "fall_power")
            t = flat_table(clk.split("timing_type : minimum_period;")[1], "rise_constraint")
            leaks = dict(re.findall(r'when : "(!?CEB)";\s*value : ([.\d]+);', lib))
            on, off = (float(leaks[k]) * 1e-6 for k in ("!CEB", "CEB"))
            for label, value in [("Read Current", event / voltage),
                                 ("DC Leakage", on / voltage),
                                 ("Standby Leakage", off / voltage), ("trc", t)]:
                check(abs(float(cells(label)[i]) - value) <= 0.000501,
                      f"{corner} {label} differs from rounded datasheet")
            yield dict(corner=corner, area_mm2=area / 1e6, min_cycle_ns=t,
                       dynamic_pJ_read=event, enabled_uW=on, standby_uW=off)


def calculate(rows):
    check(len({r["corner"] for r in rows}) == len(rows) == 8, "expected eight corners")
    for row in rows:
        energy = float(row["dynamic_pJ_read"])
        enabled = float(row["enabled_uW"])
        check(0 < float(row["min_cycle_ns"]) < 10, "adjacent frame timing bound")
        for occupied in (400, 425, 512):
            rate = 100 * occupied / 512  # million reads per second
            traffic = rate * 64 / 1000
            dynamic = energy * rate * 1e-3  # pJ × MHz -> µW -> mW
            total = dynamic + enabled / 1000
            check(math.isclose(total / traffic, (energy + enabled / rate) / 64),
                  "per-bit conversion")
            yield dict(corner=row["corner"], frames_per_512=occupied,
                       Mreads_s=rate, payload_Gbps=traffic,
                       dynamic_mW=dynamic, enabled_total_mW=total,
                       total_pJ_bit=total / traffic,
                       leakage_pct=enabled / (10 * total))


def render(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(x, ".12g") if isinstance(x, float) else x
                         for k, x in row.items()})
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="local, pinned .tar.gz")
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    path = HERE / "corners.csv"
    inputs = render(list(extract(args.archive))) if args.archive else path.read_text()
    rows = list(calculate(list(csv.DictReader(io.StringIO(inputs)))))
    for file, result in [(path, inputs), (HERE / "rates.csv", render(rows))]:
        if args.check:
            check(file.read_text() == result, f"{file.name} is stale")
        elif file != path or args.archive:
            file.write_text(result)
    print("Validated 8 corners × 3 traffic rates" +
          (" against the pinned package" if args.archive else " from corners.csv"))


if __name__ == "__main__":
    main()
