"""Archive/check the optional checker power reports. Supply a scratch path to import."""
import csv
import math
import re
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
logs = here/"logs"
save = len(sys.argv)>1
if save:
    work=Path(sys.argv[1])
    logs.mkdir(exist_ok=True)
    for key in ("rtl","gate","tt","ss","eco","handoff_tt","handoff_ss"):
        text=(work/(key+".log")).read_text()
        assert str(Path.home())+"/" not in text and "[ERROR" not in text
        (logs/(key+".log")).write_text("\n".join(line.rstrip() for line in text.splitlines())+"\n")
rows=[("corner traffic target cycles payload_Gbps total_mW pJ_bit area_um2 "
       "setup_ps hold_ps internal_mW switching_mW leakage_mW").split()]
for simulation in ("rtl","gate"):
    log=(logs/(simulation+".log")).read_text()
    assert log.count("PASS mode=")==5
    assert "PASS mode=faults target=0 accept=3 reject=3 payload=816" in log
    for idx,accepted in enumerate([1,1,1,2,2,3]):
        assert f"CASE {idx} cumulative_accept={accepted} cumulative_reject={idx+1-accepted}" in log
for c in ("tt","ss"):
    report=(logs/(c+".log")).read_text()
    assert "(VIOLATED)" not in report
    assert len(re.findall(r"^unannotated\s+0$",report,re.M))==4
    area=int(re.search(r"Design area (\d+) um",report)[1])
    setup,hold=[1000*float(re.search("worst slack "+kind+r" ([-.0-9]+)",report)[1]) for kind in ("max","min")]
    assert setup>0 and hold>0
    for pattern in ("random","quantized"):
        for t in (0,1):
            cycles=2048 if t else 690
            assert f"WINDOW mode={pattern} target={t} cycles={cycles}" in log
            assert f"PASS mode={pattern} target={t} accept=10 reject=0 payload=1360" in log
            chunk=report.split(f"ACTIVITY {pattern}_{t}\n")[1].split("ACTIVITY")[0]
            values=[float(v)*1000 for v in re.search(r"^Total\s+(.+)$",chunk,re.M)[1].split()[:4]]
            total=values[3]
            assert math.isclose(total,sum(values[:3]),rel_tol=1e-5)
            rate=87040/(cycles*2)
            row=[c,pattern,t,cycles,rate,total,total/rate,area,setup,hold,*values[:3]]
            rows.append([format(x,".11g") if isinstance(x,float) else str(x) for x in row])
if save:
    with (here/"results.csv").open("w",newline="") as f:
        csv.writer(f,lineterminator="\n").writerows(rows)
with (here/"results.csv").open(newline="") as f:
    assert rows==list(csv.reader(f))
for c in ("tt","ss"):
    handoff=(logs/f"handoff_{c}.log").read_text()
    late=[float(x) for x in re.findall(r"worst slack max ([-.0-9]+)",handoff)]
    assert len(late)==4 and late[0]>0
    assert (late[1]<0)==(c=="ss")
print("PASS optional parity checker: 8 power rows, 6 fault cases at RTL and gates, 8 traffic replays")
