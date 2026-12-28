"""Read global-route timing, library power and simulation checks."""
import csv,re,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from system import save
STANDALONE=('shift2','ring')
JOINED=('flat','icg','raw','split8','split16','raw8')

def grab(pat,s):
    return re.search(pat,s,re.M)[1]

def margin(block):
    return float(grab(r'([-0-9.]+) +slack \(',block))

def timing(s,layout,corner,load,bounded=False):
    alone=layout in STANDALONE
    drive='consume' if alone else 'take*'
    route='data*' if alone else 'x*'
    meta,paths=s.split('SOURCE q*\n')
    rules=meta.split('RULES\n')[1].split('WORST\n')[0]
    q,paths=paths.split('SOURCE '+drive+'\n')
    req,out=paths.split('SINK '+route+'\n')
    signal,control=out.split('SINK ceb*\n')
    count=96 if alone else 288
    def pins(txt,n):
        pts=[l.split() for l in txt.splitlines() if ' (out)' in l]
        assert len(pts)==2*n and len(set(x[-2] for x in pts))==n
        return min(float(x[2]) for x in pts),max(float(x[2]) for x in pts),max(float(x[0]) for x in pts)
    first,last,slew=pins(signal,count)
    ce_min,ce_max,ce_slew=pins(control,14 if layout.startswith('raw') else 11)
    setup=float(grab('^worst slack max +([-0-9.]+)',meta))
    hold=float(grab('^worst slack min +([-0-9.]+)',meta))
    violations=rules.count('(VIOLATED)')
    return dict(layout=layout,corner=corner,ceb_fF=load,
                area_um2=int(grab(r'^Design area (\d+)',meta)),setup_ns=setup,hold_ns=hold,
                pin_violations=violations,rc_missing=int(grab(r'Found (\d+) unannotated drivers',meta)),
                q_slack_ns=margin(q),consume_or_take_slack_ns=margin(req),
                data_early_ns=first,data_late_ns=last,data_slew_ns=slew,
                ceb_early_ns=ce_min,ceb_late_ns=ce_max,ceb_slew_ns=ce_slew,
                sta_pass=int(min(setup,hold)>=0 and not violations),
                interface_screen=int(not alone and min(setup,hold)>=0 and not violations and
                                     slew<=(.50 if bounded else .30) and ce_slew<=(.40 if bounded else .15) and first>=.15))

def power(data,layout,corner):
    prices=[]
    for section in data.split('ACTIVITY ')[1:]:
        name=section.splitlines()[0]
        assert int(grab('^unannotated +(\\d+)',section))==0
        cov=int(grab('^vcd +(\\d+)',section))
        internal,switching,leakage,total=[float(x)*1e3 for x in grab('^Total +(.+)',section).split()[:4]]
        assert abs(internal+switching+leakage-total)<1e-4
        prices.append(dict(layout=layout,corner=corner,pattern=name,pins=cov,internal_mW=internal,
                           switching_mW=switching,leakage_mW=leakage,total_mW=total))
    assert prices[-1]['pattern']=='quiet' and len(prices)==(4 if layout in STANDALONE else 3)
    for p in prices:
        diff=p['total_mW']-prices[-1]['total_mW']
        quiet=p['pattern']=='quiet'
        yield dict(**p,cycles=548,SRAM_reads=0 if quiet else 512 if layout.startswith('raw') else 384,
                   grouped_bits=0 if quiet else 49152,incremental_pJ_bit='' if quiet else diff*3288/49152)

def collect(root,variants,bounded=False):
    times,energy=[],[]
    for layout in variants:
        d=root/layout/'repaired'
        solo=layout in STANDALONE
        if not solo:
            assert (d/'gate.csv').read_bytes()==(HERE.parents[1]/'results.csv').read_bytes()
        for mode in (['random','small','zeros','quiet'] if solo else ['random','quantized','quiet']):
            stamps=re.findall(r'^#(\d+)$',(d/(mode+'.vcd')).read_text(),re.M)
            assert int(stamps[-1])-int(stamps[0])==548*6000
            check=(d/(mode+'.check')).read_text()
            expected=0 if mode=='quiet' else 512 if layout.startswith('raw') else 384
            if solo: assert f'reads={expected} ' in check
            else: assert int(grab(r'^REQUESTS (\d+)',check))==expected
        for corner in ('tt','ss','ff'):
            for load in ((20,) if solo else (20,9,15) if bounded else (20,8,15)):
                s=(d/(corner+('.log' if solo else f'.{load}.corner.log' if bounded else f'.{load}.log'))).read_text()
                if bounded:
                    nets=re.findall(r'^ (\S+)\n?',s.split('Found 0 partially unannotated drivers.')[0],re.M)
                    assert len(nets)==int(grab(r'Found (\d+) unannotated drivers',s))
                    assert all(re.fullmatch(r'clkload\d+/Y',x) for x in nets),nets
                times.append(timing(s.split('ACTIVITY ')[0],layout,corner,load,bounded))
                if load==20: energy.extend(power(s,layout,corner))
    return times,energy

if __name__=='__main__':
    t,p=collect(Path(sys.argv[1]),STANDALONE+JOINED)
    save(HERE/'timing.csv',t)
    save(HERE/'power.csv',p)
    t,p=collect(Path(sys.argv[1]),JOINED,True)
    save(HERE/'corner.csv',t)
    save(HERE/'activity.csv',p)
