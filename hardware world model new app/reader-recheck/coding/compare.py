"""Compare active data-link energy with an explicitly separate decoder estimate."""
import csv
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(filename):
    with (HERE / filename).open() as f:
        return list(csv.DictReader(f))


def matched():
    runs = read("spice.csv")
    assert len(runs) == 8 and {(r["series"], r["lane"]) for r in runs} == {
        (code, str(first)) for code in ("raw", "gray_plane") for first in (0, 2, 4, 6)}
    params = ("traffic", "gbps", "pF", "vio", "skew_ps", "nbytes", "byte_index",
              "ref_offset_mV", "load_fF", "step_ps", "corner", "temp_C", "mux",
              "cq_ps", "R_ohm", "L_nH", "mutual_pF", "up", "down", "drive", "rs")
    assert len({tuple(r[p] for p in params) for r in runs}) == 1
    assert runs[0]["traffic"] == "quantized" and runs[0]["mux"] == "True"
    cost = next(float(r["incremental_pJ_bit"])*1000 for r in read("decoder.csv")
                if r["traffic"] == "quantized" and r["mode"] == "gray_plane")
    for lane in ("0", "2", "4", "6", "all"):
        a, b = ([r for r in runs if r["series"] == name and lane in (r["lane"], "all")]
                for name in ("raw", "gray_plane"))
        assert [r["lane"] for r in a] == [r["lane"] for r in b]
        assert all(r["checked"] == "256" for r in a+b)
        ok = all(r["pass_screen"] == "1" for r in a+b)
        raw, coded = [mean(float(r["total_fJ"]) for r in group) for group in (a, b)]
        io_a, io_b = [mean(float(r["tx_io_fJ"]) for r in group) for group in (a, b)]
        count = 256*len(a)
        yield dict(first_lane=lane, bits_per_case=count, both_pass=int(ok),
                   raw_changes=sum(int(r["transitions"]) for r in a),
                   gray_plane_changes=sum(int(r["transitions"]) for r in b),
                   raw_TX_IO_fJ_bit=io_a, gray_plane_TX_IO_fJ_bit=io_b,
                   raw_fJ_bit=raw, gray_plane_fJ_bit=coded,
                   link_saving_fJ_bit=raw-coded if ok else None, decoder_delta_fJ_bit=cost,
                   conditional_net_saving_fJ_bit=raw-coded-cost if ok else None)


if __name__ == "__main__":
    rows = list(matched())
    with (HERE/"compare.csv").open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: format(v, ".10g") if isinstance(v, float) else v
                          for k, v in row.items()})
    print(rows[-1])
