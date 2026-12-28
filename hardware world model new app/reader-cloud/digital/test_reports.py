"""Validate the main study and regenerate the five tables in memory."""
import csv
import math
from collect import HERE, extract, formatted

def check():
    tables=extract()
    assert {k:len(v) for k,v in tables.items()}=={
        "results":8,"timing":4,"power":16,"ports":8,"guard":6}
    for table,rows in tables.items():
        with (HERE/(table+".csv")).open(newline="") as f:
            assert list(csv.reader(f))==formatted(table,rows),table
    for row in tables["results"]:
        c,p,limited,cycles,bits,rate,tx,rx,total,pj,escapes,duty,tx_pj,rx_pj,w4=row
        assert bits==5*8*17*128 and escapes==0
        assert math.isclose(rate,21.25 if limited else 64*136/137)
        assert math.isclose(w4,rate*16/17)
        assert math.isclose(tx_pj+rx_pj,pj)
        assert math.isclose((rx+tx)*cycles*2/bits,pj)
    for row in tables["timing"]:
        assert min(row[4:6])>0 and row[6]==0
    for row in tables["guard"]:
        assert min(row[4:6])>0 and row[6]==0
    for c in ("tt","ss"):
        phases=[row for row in tables["ports"] if row[0]==c]
        assert max(row[3] for row in phases)<950
        assert max(row[6] for row in phases)<270
        assert min(row[7] for row in phases)>(335 if c=="tt" else 430)
    print("PASS 42 power, timing and interface rows plus 10 RTL/gate scenarios")

if __name__=="__main__":
    check()
