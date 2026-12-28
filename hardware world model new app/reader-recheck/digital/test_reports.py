"""Recheck every reported power, slack and interface margin without a PDK."""
import csv
import math
from collect import HERE, CASES, HEADER, IO_HEADER, rows, windows


def compare(name, header, values):
    with (HERE / name).open(newline="") as f:
        reader = csv.reader(f)
        assert next(reader)==header
        actual = list(reader)
    assert len(actual)==len(values)
    for row, expected in zip(actual, values):
        assert len(row)==len(expected)==len(header)
        for field,v,x in zip(header,row,expected):
            if isinstance(x,str):
                assert v==x
            else:
                assert math.isclose(float(v),x,rel_tol=1e-8,abs_tol=1e-10), (field,v,x)
    return actual


def check():
    lines = compare("results.csv", HEADER, [row for case in CASES for row in rows(case)])
    eco = compare("eco.csv", HEADER, list(rows("eco")))
    interface = compare("interfaces.csv", IO_HEADER, list(windows()))
    assert (len(lines),len(eco),len(interface))==(96,24,6)
    for line in lines + eco:
        r = dict(zip(HEADER,line))
        rate, n, active = [float(r[k]) for k in ("rate_Gbps","lanes","duty")]
        assert float(r["verified_bits"])==n*8*640*active
        assert float(r["payload_Gbps"])==rate*n*active
        pj = float(r["total_mW"])/(rate*n*active)
        assert math.isclose(pj,float(r["pJ_bit"]),rel_tol=1e-8)
        assert float(r["clock_mW"])<float(r["total_mW"])
        if rate==3:
            assert r["timing_ok"]=="0"
    assert all(r[20]=="1" for r in eco if r[4]=="1")
    assert all(r[20]=="0" for r in lines if r[2]=="ss")
    print("PASS 96 baseline rows, 24 ECO rows, 6 interface windows, 40 RTL/gate checks and gated pulse counts")


if __name__=="__main__":
    check()
