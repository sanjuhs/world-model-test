"""Regenerate compact idle or low-duty data using the archived power reports."""
import csv
import math
import re
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
LOG=HERE/"logs"
LOG.mkdir(exist_ok=True)
def extract(case,work=None):
    def archive(source,name):
        if work:
            text=(work/source).read_text()
            assert '[ERROR' not in text and 'FATAL' not in text and str(Path.home())+'/' not in text
            (LOG/name).write_text('\n'.join(line.rstrip() for line in text.splitlines())+'\n')
        return (LOG/name).read_text()
    low=case=='nine'
    samples=4096 if low else 2048
    payload=156672 if low else 0
    verify=archive(case+'.log',case+'.log')
    clocks=archive("audit.log","audit.log")
    if low:
        for tag in ("random","quantized"):
            assert f"PASS mode={tag} target=1 checked=8192 valid=2448 starts=18 errors=0 escapes=0" in verify
            assert f"PASS mode={tag} target=1 accept=18 reject=0 payload=2448" in verify
            for name in ("sender","receiver"):
                assert f"CLOCK {tag} {name} edges=4096" in clocks
            assert f"CLOCK checker_{tag} dut edges=4096" in clocks
    else:
        assert "PASS idle 2048 periods, zero accepted bits" in verify
        for name in ("sender","receiver","dut"):
            assert f"CLOCK idle {name} edges=2048" in clocks
    out=[]
    for block in ('tx','rx','checker'):
        report=archive(f'{block}/{case}.log',f'{block}_{case}.log')
        assert len(re.findall(r'^unannotated\s+0$',report,re.M))==(2 if low else 1)
        assert min(float(x) for x in re.findall(r"worst slack (?:max|min) ([-.0-9]+)",report))>0
        for traffic in (('random','quantized') if low else ('idle',)):
            part=report.split('ACTIVITY '+traffic+'\n')[1].split('ACTIVITY')[0]
            fields=[1000*float(v) for v in re.search('^Total +(.+)$',part,re.M)[1].split()[:4]]
            assert math.isclose(fields[3],sum(fields[:3]),rel_tol=1e-5)
            out.append([block,fields[3],traffic,'tt',samples,payload,payload/(samples*2),*fields[:3]])
    rows=['block total_mW traffic corner cycles body_bits body_Gbps internal_mW switching_mW leakage_mW'.split()]
    rows.extend([[format(x,'.11g') if isinstance(x,float) else str(x) for x in row] for row in out])
    path=HERE/(case+'.csv')
    if work:
        with path.open('w',newline='') as f:
            csv.writer(f,lineterminator='\n').writerows(rows)
    with path.open(newline='') as f:
        assert rows==list(csv.reader(f))
    print(f'PASS {len(out)} {case} power rows')
def compare():
    def read(name):
        with (HERE/name).open(newline="") as f:
            return list(csv.DictReader(f))
    idle={r['block']:float(r['total_mW']) for r in read("idle.csv")}
    ten={b:{r['traffic']:float(r[k]) for r in read(path) if r["target"]=="1" and r["corner"]=="tt"}
         for b,k,path in (("tx","tx_mW","../digital/results.csv"),("rx","rx_mW","../digital/results.csv"),
                          ("checker","total_mW","../digital/check/results.csv"))}
    worst=0
    for row in read("nine.csv"):
        b=row["block"]
        nine=float(row["total_mW"])
        pred=0.1*idle[b]+0.9*ten[b][row["traffic"]]
        worst=max(worst,abs(pred-nine)/nine)
        assert idle[b]<nine<ten[b][row["traffic"]]
    print(f"9 t/s interpolation versus direct replay: worst block difference {worst:.5%}")
    assert worst<0.001


if __name__=='__main__':
    if len(sys.argv)>1:
        extract(sys.argv[2],Path(sys.argv[1]))
    else:
        for case in ('idle','nine'):
            extract(case)
        compare()
