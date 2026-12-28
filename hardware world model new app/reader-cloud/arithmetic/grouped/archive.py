"""Apply the same pin timing, power and replay reductions as the tap16 study."""
from pathlib import Path
import re,sys
from counts import count
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parents[1]/'stream'/'clocked'))
from results import CASES,match,save,screen,power_rows

root=Path(sys.argv[1])
tables=dict(power=[],replays=[],windows=[],repairs=[],edges=[])
for variant in ('RADIX','BOOTH','TABLE','PAIRBOOTH','PAIRRADIX'):
    initial=root/variant/'repaired'/'fix'
    tapped=initial/'output'
    final=tapped/'setup' if variant in ('TABLE','PAIRRADIX') else tapped
    taplog=(tapped/'tap.log').read_text()
    before,after=map(float,re.findall(r' +([-0-9.]+) [v^] x_take \(out\)',taplog))
    tables['repairs'].append(dict(variant=variant,take_before_ns=before,take_tap_ns=after,
        strict_tap_setup_ns=float(match(r'^worst slack max +([-0-9.]+)',taplog)),
        strict_tap_hold_ns=float(match(r'^worst slack min +([-0-9.]+)',taplog)),extra_setup=int(final!=tapped)))
    tables['windows'].extend(screen(final,variant))
    for name,d,trace in [(variant,final,final),(variant+'_initial',initial,initial/'edges')]:
        for m in CASES:
            cycles=int(match('^PASS '+m+r' cycles=(\d+)',(d/f'{m}.check').read_text()))
            tables['replays'].append(dict(variant=name,pattern=m,cycles=cycles,passed=1))
        batch=list(power_rows(name,trace,500/3))
        quiet={r['corner']:r['total_mW'] for r in batch if r['activity']=='quiet'}
        for r in batch:
            log=(trace/(r['corner']+'.log')).read_text()
            missing=int(match(r'^Found (\d+) unannotated drivers',log))
            if d==trace:
                assert len(re.findall(r'^ clkload\d+/Y',log,re.M))==missing
            inc=(r['total_mW']-quiet[r['corner']])/r['offered_GMAC_s'] if r['MACs'] else ''
            tables['power'].append(dict(method='vcd_clock',rc_missing=missing,increment_pJ_MAC=inc,**r))
best=root/'PAIRRADIX'/'repaired'/'fix'/'output'/'setup'/'broad'
tables['windows'].extend(screen(best,'PAIRWIDE'))
for m in CASES:
    cycles=int(match('^PASS '+m+r' cycles=(\d+)',(best/f'{m}.check').read_text()))
    tables['replays'].append(dict(variant='PAIRWIDE',pattern=m,cycles=cycles,passed=1))
batch=list(power_rows('PAIRWIDE',best,500/3))
idle={r['corner']:r['total_mW'] for r in batch if r['activity']=='quiet'}
for r in batch:
    text=(best/(r['corner']+'.log')).read_text()
    missing=int(match(r'^Found (\d+) unannotated drivers',text))
    assert len(re.findall(r'^ clkload\d+/Y',text,re.M))==missing
    inc=(r['total_mW']-idle[r['corner']])/r['offered_GMAC_s'] if r['MACs'] else ''
    tables['power'].append(dict(method='vcd_clock',rc_missing=missing,increment_pJ_MAC=inc,**r))
for name,rows in tables.items():
    if rows:
        save(src/(name+'.csv'),rows)
        print(name,len(rows),flush=True)
for variant in ('RADIX','BOOTH','TABLE','PAIRBOOTH','PAIRRADIX'):
    d=root/variant/'repaired'/'fix'/'output'
    if variant in ('TABLE','PAIRRADIX'):
        d=d/'setup'
    for mode in ['random','quantized','quiet']:
        tables['edges'].append(dict(variant=variant,**count(d,mode)))
for m in ['random','quantized','quiet']:
    tables['edges'].append(dict(variant='PAIRWIDE',**count(best,m)))
save(src/'edges.csv',tables['edges'])
print('edges',len(tables['edges']))
