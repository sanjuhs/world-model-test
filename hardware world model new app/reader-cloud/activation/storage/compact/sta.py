"""Summarize the compact single-bank input bounds and all output windows."""
from pathlib import Path
import csv
import re
import sys

HERE = Path(__file__).resolve().parent


def get(pattern, text):
    return re.search(pattern, text, re.M)[1]


def parse(folder, kind, corner):
    text = (folder/'sta'/(corner+'.sta')).read_text()
    area = int(get(r'Design area (\d+) um',text))
    extra = int(get(r'Found (\d+) unannotated drivers',text))
    assert len(re.findall(r'^ clkload\d+/Y',text,re.M))==extra
    assert 'Found 0 partially unannotated' in text
    for case in text.split('CASE ')[1:]:
        tag,load,slew,take,late,early = case.splitlines()[0].split()
        head,hold = case.split('\nHOLD\n')
        setup = float(get('worst slack max +([-0-9.]+)',head))
        margin = float(get('worst slack min +([-0-9.]+)',head))
        violations = head.count('(VIOLATED)')
        fields = dict(layout=kind,corner=corner,scenario=tag,area_um2=area,load_fF=1000*float(load),
                      take_max_ns=take,q_min_ns=early,q_max_ns=late,q_slew_ns=slew,
                      setup_ns=setup,hold_ns=margin,pin_violations=violations,rc_missing=extra,
                      pass_sta=int(min(setup,margin)>=0 and violations==0))
        prefix, *outputs = hold.split('\nOUTPUT ')
        worst,q_path,t_path = prefix.split('\nINPUT ')
        fields['hold_from'] = get(r'^Startpoint: (\S+)',worst)
        for label,part in [('q',q_path),('take',t_path)]:
            fields[label+'_setup_ns'] = float(get(r'([-0-9.]+) +slack \(',part))
        for group,n,part in zip(['x','ceb','addr'],[288,1,8],outputs,strict=True):
            assert part.startswith(group)
            pins = [r.split() for r in part.splitlines() if '(out)' in r]
            assert len(pins)==2*n and len(set(p[-2] for p in pins))==n
            fields[group+'_early_ns'] = min(float(p[-4]) for p in pins)
            fields[group+'_late_ns'] = max(float(p[-4]) for p in pins)
            fields[group+'_slew_ns'] = max(float(p[-6]) for p in pins)
        yield fields


def check(rows):
    assert len(rows)==42
    prior=[row for row in rows if row['layout']=='base']
    failures = {(r['scenario'],r['corner']) for r in prior if int(r['pass_sta'])==0}
    assert failures=={('short','ss'),('short','tt')}
    assert all(r['hold_from'].startswith('q[') for r in prior if not int(r['pass_sta']))
    final=[row for row in rows if row['layout']=='early']
    assert len(final)==21 and all(int(r['pass_sta']) for r in final)
    assert all(float(r['x_early_ns'])>=.15 and float(r['x_late_ns'])<=3.9 for r in final)
    assert all(max(float(r[k+'_slew_ns']) for k in ('ceb','addr'))<=.4 for r in final)
    for c in ['tt','ss','ff']:
        r={r['scenario']:r for r in final if r['corner']==c}
        assert len(r)==7
        assert float(r['light']['ceb_early_ns']) < float(r['gate']['ceb_early_ns'])
        assert abs(float(r['ref']['take_setup_ns']) - float(r['gate']['take_setup_ns'])-.60)<.00001


if __name__=='__main__':
    csvpath=HERE/'timing.csv'
    if len(sys.argv)==2:
        root=Path(sys.argv[1])
        res=[r for folder,kind in [(root,'base'),(root/'early','early')]
             for c in ('tt','ss','ff') for r in parse(folder,kind,c)]
        check(res)
        with csvpath.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(res[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(res)
    with csvpath.open() as f:
        check(list(csv.DictReader(f)))
    print('Verified 42 controller timing cases')
