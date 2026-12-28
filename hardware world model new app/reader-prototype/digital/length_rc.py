"""Sensitivity only. Reuse the global tree and impose per-net detailed-route total R and C."""
import csv
from pathlib import Path

# R/square divided by width and converted to kOhm per um.
R = {"MET1": 0.1122 / .09 / 1000,
     **{f"MET{i}": .0914 / .10 / 1000 for i in range(2, 6)}}


def make():
    with open("wires.csv") as f:
        geometry = {r["net"]: r for r in csv.DictReader(f)}
    blocks = Path("global.spef").read_text().split("*D_NET ")
    out = [blocks.pop(0)]
    total_c = total_global = explicit = 0
    fallback = 0
    for block in blocks:
        name, rest = block.split(" ", 1)
        wire = geometry.pop(name)
        cap = float(wire["ground_pF"])
        res = sum(x * float(wire[f"{layer}_um"]) for layer, x in R.items())
        header, body = rest.split("\n", 1)
        conn, body = body.split("*CAP\n")
        caps, body = body.split("*RES\n")
        resistances, _ = body.split("*END")
        clist = [r.split() for r in caps.strip().splitlines()]
        rlist = [r.split() for r in resistances.strip().splitlines()]
        assert all(len(r) == 3 for r in clist)
        assert all(len(r) == 4 for r in rlist)
        old_c = sum(float(r[-1]) for r in clist)
        old_r = sum(float(r[-1]) for r in rlist)
        total_global += float(header)
        explicit += old_c
        total_c += cap
        if old_c == 0 and cap > 0:
            fallback += 1
            # Rare zero-length global nets. Put the full C on one connected node.
            clist = [["1", rlist[0][1], str(cap)]]
            old_c = cap
        out.extend([f"*D_NET {name} {cap:.12g}\n", conn, "*CAP\n"])
        for row in clist:
            row[-1] = format(float(row[-1]) * cap / (old_c or 1), ".12g")
            out.append(" ".join(row) + "\n")
        out.append("*RES\n")
        for row in rlist:
            value = float(row[-1]) * res / old_r if old_r else res / len(rlist)
            row[-1] = format(value, ".12g")
            out.append(" ".join(row) + "\n")
        out.append("*END\n\n")
    assert not geometry
    Path("length.spef").write_text("".join(out))
    print(f"Global SPEF network totals {total_global:.8f} pF, explicit CAP sum {explicit:.8f} pF.")
    print(f"DEF length-based total {total_c:.8f} pF, {fallback} CAP fallbacks in {len(blocks)} nets.")


if __name__ == "__main__":
    make()
