"""Archive implementation evidence and compute the paired power and port windows."""
from pathlib import Path
import csv
import math
import re
import sys

HERE = Path(__file__).resolve().parent
LOG = HERE / "logs"
ENDS = ("tx","rx")
CORNERS = ("tt","ss")
FIELDS = {
    "results": "corner traffic target cycles payload_bits payload_Gbps tx_mW rx_mW total_mW pJ_bit "
               "escapes duty tx_pJ_bit rx_pJ_bit w4_Gbps",
    "power": "endpoint corner traffic target internal_mW switching_mW leakage_mW total_mW",
    "timing": "endpoint corner voltage_V area_um2 setup_ps hold_ps slew_cap_violations unannotated_drivers",
    "ports": "corner phase tx_min_ps tx_max_ps rx_min_ps rx_max_ps rx_min_normalized_ps rx_max_normalized_ps",
    "guard": "corner slew_ps min_normalized_ps max_normalized_ps setup_ps hold_ps slew_cap_violations",
}


def archive(work):
    LOG.mkdir(exist_ok=True)

    def save(key, text):
        if any(x in text for x in ("[ERROR","FATAL",str(Path.home()) + "/")):
            raise ValueError("Inspect solver report "+key)
        (LOG/(key+".log")).write_text("\n".join(line.rstrip() for line in text.splitlines())+"\n")

    for name in ("rtl","gate","audit"):
        save(name,(work/(name+".log")).read_text())
    for end in ENDS:
        root=work/end
        logs = []
        for name in ("synth","route","eco"):
            report=(root/(name+".log")).read_text()
            if "[ERROR" in report:
                raise ValueError("Implementation error "+end)
            logs += [name.upper()]
            logs += [line for line in report.splitlines() if any(key in line for key in
                     ("Chip area", "Design area", "TritonCTS found", "worst slack",
                      "[WARNING", "Resized ", "Inserted ", "Yosys "))]
        save(end+"_build","\n".join(logs))
        for corner in CORNERS:
            for kind in (("ports","power","guard") if end=="rx" else ("ports","power")):
                name=f"{kind}_{corner}"
                save(f"{end}_{name}",(root/(name+".log")).read_text())


def slack(report):
    return [1000*float(re.search("worst slack "+kind+r" ([-.0-9]+)",report)[1]) for kind in ("max","min")]


def paths(report,j):
    selected=report.split(f"PHASE {j}\n")[1].split("PHASE")[0]
    sections=selected.split("Path Type: ")[1:]
    assert len(sections)==2
    d={}
    for section in sections:
        kind=section[:3]
        value=float(re.search(r"^ +([.0-9]+) +data arrival time",section,re.M)[1])
        margin=float(re.search(r"^ +([-.0-9]+) +slack ",section,re.M)[1])
        d[kind]=(1000*value,1000*margin)
    return d


def extract():
    data = {key:[] for key in FIELDS}
    def log(name):
        return (LOG/(name+".log")).read_text()

    rtl,gate,audit=map(log,("rtl","gate","audit"))
    assert "PASS mode=stress target=0 checked=829 valid=410 starts=4 errors=4 escapes=136" in rtl
    assert [s for s in rtl.splitlines() if s.startswith(("PASS","WINDOW"))] == [
        s for s in gate.splitlines() if s.startswith(("PASS","WINDOW"))]
    for corner,voltage in (("tt",1.2),("ss",1.08)):
        timing, power = {},{}
        for end in ENDS:
            build=log(end+"_build")
            assert "TritonCTS found 1 clock nets" in build
            timing[end]=r=log(f"{end}_ports_{corner}")
            power[end]=p=log(f"{end}_power_{corner}")
            assert slack(r)==slack(p)
            area=float(re.search(r"Design area ([0-9.]+) um",p)[1])
            assert area==float(re.findall(r"Design area ([0-9.]+) um",build)[-1])
            missing=int(re.search(r"Found (\d+) unannotated drivers",r)[1])
            limits=r.split("PHASE")[0].split("max slew")[-1]
            electrical=limits.count("(VIOLATED)")
            assert len(re.findall(r"^unannotated\s+0$",p,re.M))==4
            data["timing"].append([end,corner,voltage,area,*slack(r),electrical,missing])
        for j in range(4):
            tx,rx=paths(timing["tx"],j),paths(timing["rx"],j)
            # The nominal normalized RX arrival band is 300-400 ps.
            lo,hi = 300-rx["min"][1],400+rx["max"][1]
            data["ports"].append([corner,j,tx["min"][0],tx["max"][0],lo+j*500,hi+j*500,lo,hi])
        for section in log(f"rx_guard_{corner}").split("JOINT ")[1:]:
            slew,lo,hi=[1000*float(x.split("=")[1]) for x in section.splitlines()[0].split()]
            data["guard"].append([corner,slew,lo,hi,*slack(section),section.count("(VIOLATED)")])
        for traffic in ("random","quantized"):
            for target in (0,1):
                label=f"mode={traffic} target={target}"
                m=re.search("WINDOW "+label+r" cycles=(\d+) payload_bits=(\d+) escapes=(\d+)",gate)
                cycles,bits,escapes=map(int,m.groups())
                assert f"PASS {label} checked={cycles*2} valid=1360 starts=10 errors=0" in gate
                assert f"AUDIT {label} clocks_per_endpoint={cycles} duration_ps={2000*cycles}" in audit
                assert cycles==(2048 if target else 685+escapes)
                totals=[]
                for end in ENDS:
                    block=power[end].split(f"ACTIVITY {traffic}_{target}\n")[1].split("ACTIVITY")[0]
                    values=re.search(r"^Total\s+(.+)$",block,re.M)[1].split()
                    mw=[1000*float(x) for x in values[:4]]
                    assert math.isclose(sum(mw[:3]),mw[3],rel_tol=1e-5)
                    totals.append(mw[3])
                    data["power"].append([end,corner,traffic,target,*mw])
                rate = bits/(cycles*2)
                data["results"].append([corner,traffic,target,cycles,bits,rate,*totals,
                    sum(totals),sum(totals)/rate,escapes,rate/64,
                    totals[0]/rate,totals[1]/rate,rate*16/17])
    return data


def formatted(table, rows):
    return [FIELDS[table].split()]+[[format(val,".11g") if isinstance(val,float) else str(val)
                                     for val in row] for row in rows]


if __name__=="__main__":
    archive(Path(sys.argv[1]))
    for table,rows in extract().items():
        with (HERE/(table+".csv")).open("w",newline="") as f:
            csv.writer(f,lineterminator="\n").writerows(formatted(table,rows))
        print(f"Saved {len(rows)} rows to {table}.csv")
