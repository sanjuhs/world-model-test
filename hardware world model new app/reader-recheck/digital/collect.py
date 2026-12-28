"""Build a compact, recheckable power and timing dataset from OpenROAD reports."""
from pathlib import Path
import csv
import math
import re
import sys

HERE = Path(__file__).resolve().parent
LOG = HERE / "logs"
CASES = ("16_1","32_1","32_0","64_1")
HEADER = ("lanes icg corner voltage_V rate_Gbps traffic duty verified_bits payload_Gbps "
          "internal_mW switching_mW leakage_mW total_mW pJ_bit setup_ns hold_ns violations "
          "area_um2 slew_violations cap_violations timing_ok clock_mW clock_switching_mW").split()


def short(report):
    if "[ERROR" in report or "FATAL" in report or "/Users/" in report or "/home/" in report:
        raise ValueError("Inspect report for error or private path")
    return "\n".join(line.rstrip() for line in report.strip().splitlines()) + "\n"


def build(work, case):
    logs = [(work / case / name).read_text() for name in
            ("synth.log","route.log","check.log","audit.log")]
    synth, route, check, audit = logs
    if "skipped for CTS" in route or "[ERROR" in synth + route:
        raise ValueError("Inspect CTS or build")
    info = [line for line in synth.splitlines() if "Chip area" in line or
            "FFs." in line or "ICGX" in line or line.startswith("Yosys ")]
    info += [line for line in route.splitlines() if any(x in line for x in
             ("TritonCTS found", "Generating H-Tree topology", "Design area",
              "[WARNING", "hold buffers", "worst slack"))]
    (LOG / f"{case}_build.log").write_text(short("\n".join(info) + "\n" + check + audit))


def rows(case):
    n, gate = (32,1) if case=="eco" else map(int,case.split("_"))
    info = (LOG / f"{case}_build.log").read_text()
    assert f"TritonCTS found {3+5*gate} clock nets" in info
    if gate:
        assert f"Converted {16*n} FFs." in info
    area = float(re.findall(r"Design area ([.0-9]+) um",info)[-1])
    for rate in (1,2,3):
        for corner, voltage in (("tt",1.2),("ss",1.08)):
            path = LOG / f"{case}_{corner}_{rate}.log"
            report = path.read_text()
            assert len(re.findall(r"^unannotated\s+0$", report, re.M)) == 4
            setup, hold = [float(re.search(r"worst slack "+key+r" ([-.0-9]+)", report)[1])
                           for key in ("max","min")]
            limits = report.partition("ACTIVITY")[0]
            slew = limits.partition("max slew")[2].partition("max capacitance")[0].count("(VIOLATED)")
            cap = limits.partition("max capacitance")[2].count("(VIOLATED)")
            ok = int(min(setup,hold) >= 0 and not slew+cap)
            for pat in ("random","quantized"):
                for used in (425,640):
                    bits = used*n*8
                    payload = bits*rate/5120
                    assert info.count(f"PASS lanes={n} traffic={pat} used={used} received={used} bits={bits}") == 2
                    assert f"CLOCK traffic={pat} used={used} tx_fast=2560 rx_fast=2560 tx_word=640 ECK={[used]*(gate*5)}" in info
                    block = report.split(f"ACTIVITY {pat}_{used}\n")[1].split("ACTIVITY")[0]
                    def power(group):
                        values = re.search("^"+group+r"\s+(.+)$",block,re.M)[1].split()
                        parts = [float(val)*1000 for val in values[:4]]
                        assert math.isclose(sum(parts[:3]),parts[3],rel_tol=2e-5)
                        return parts
                    p = power("Total")
                    clk = power("Clock")
                    yield [n,gate,corner,voltage,rate,pat,used/640,bits,payload,*p,p[3]/payload,
                           setup,hold,slew+cap,area,slew,cap,ok,clk[3],clk[1]]


def write_data(name, header, lines):
    with (HERE / name).open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(header)
        w.writerows([[format(x,".10g") if isinstance(x,float) else x for x in row] for row in lines])
    print(f"Collected {len(lines)} rows in {name}")


IO_CASES = ("32_1", "32_0", "eco")
IO_HEADER = "design corner tx_earliest_ps tx_latest_ps rx_setup_ps rx_hold_ps".split()


def windows():
    for case in IO_CASES:
        for corner in ("tt","ss"):
            report = (LOG/f"{case}_io_{corner}.log").read_text()
            tx,rx=report.split("RX INTERFACE")
            arrivals=[float(val) for val in re.findall(r"^ +([.0-9]+) +data arrival time",tx,re.M)]
            hold,setup=[float(val) for val in re.findall(r"^ +([-.0-9]+) +slack \(",rx,re.M)]
            assert len(arrivals)==2 and min(arrivals)==arrivals[0]
            # At 1 Gb/s the rising-edge spacing is 2 ns. The assumed port
            # transition window is 0.30-0.40 ns from the previous reference.
            yield [case,corner,*[1000*x for x in arrivals],1000*(2-.4-setup),1000*(.3-hold)]


def write(work):
    LOG.mkdir(exist_ok=True)
    for case in (*CASES,"eco"):
        if case != "eco":
            build(work,case)
        else:
            old=(LOG/"32_1_build.log").read_text().split("PASS lanes=")[0]
            data = old + "SS ECO\n" + "\n".join((work/case/name).read_text()
                                         for name in ("eco.log","check.log","audit.log"))
            (LOG/"eco_build.log").write_text(short(data))
        for rate in (1,2,3):
            for corner in ("tt","ss"):
                name = f"{corner}_{rate}.log"
                report = (work/case/name).read_text()
                (LOG/f"{case}_{name}").write_text(short(report))
        if case in IO_CASES:
            for corner in ("tt","ss"):
                name=f"io_{corner}.log"
                (LOG/f"{case}_{name}").write_text(short((work/case/name).read_text()))
    write_data("results.csv",HEADER,[row for case in CASES for row in rows(case)])
    write_data("eco.csv",HEADER,list(rows("eco")))
    write_data("interfaces.csv",IO_HEADER,list(windows()))

if __name__ == "__main__":
    write(Path(sys.argv[1]))
