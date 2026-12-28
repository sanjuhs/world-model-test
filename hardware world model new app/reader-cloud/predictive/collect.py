"""Parse Watt reports. Tie each result to its activity and separate timing screen."""
import csv,sys,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from system import save,pick

def collect(name,build='routed'):
    top,c,load,_=name.name.split('.')
    local=build=='local'
    timing=pick(HERE/'physical'/('local_timing.csv' if local else 'timing.csv'),
                top=top,corner=c,load_fF=load,input_slew_ps=250 if top in ('bridge','packer') else 300)
    txt=name.read_text()
    def first(p):return float(re.search(p,txt)[1])
    assert 'Error:' not in txt and 'Power (Watts)' in txt
    assert first('Design area (\\d+)')==int(timing['area_um2'])
    assert first('Found (\\d+) unannotated drivers')==int(timing['rc_missing'])
    assert first('Found (\\d+) partially unannotated')==0
    for mode,key in [('max','setup_ps'),('min','hold_ps')]:
        assert abs(first('worst slack '+mode+r' ([-.0-9]+)')-float(timing[key]))<.001,(name,key)
    errors=txt.count('(VIOLATED)')
    assert errors==int(timing['rule_violations']),(name,errors,timing)
    assert txt.count('ACTIVITY ')==2*dict(stream=3,fold=3,packer=2,bridge=5)[top]
    for part in txt.split('METHOD ')[1:]:
        method=part.splitlines()[0]
        idle=None
        for report in part.split('ACTIVITY ')[1:]:
            mode=report.splitlines()[0]
            edge=pick(HERE/'replay/edges.csv',build=build,top=top,mode=mode)
            pins=int(re.search(r'Annotated (\d+) pin',report)[1])
            assert int(re.search(r'unannotated\s+(\d+)',report)[1])==0
            def numbers(group):
                return [float(v)*1000 for v in re.search('^'+group+r'\s+(.*)$',report,re.M)[1].split()[:4]]
            i,s,l,t=numbers('Total')
            assert abs(t-i-s-l)<1e-5
            if mode=='quiet':idle=t
            assert idle is not None
            duration=int(edge['duration_ps'])*.001
            macs=8192 if top in ('fold','stream') else 4*3*3*4096
            above=(t-idle)*duration
            yield dict(build=build,top=top,corner=c,load_fF=int(load),mode=mode,method=method,
                       pins=pins,match=int(edge['matches_mapped']),duration_ns=duration,
                       STA=int(timing['sta_ok']),screen=int(timing['screen_ok']),area_um2=int(timing['area_um2']),
                       internal_mW=i,switching_mW=s,leakage_mW=l,clock_mW=numbers('Clock')[3],
                       total_mW=t,increment_pJ_window=above,increment_pJ_MAC=above/macs if mode!='quiet' else '')

def parse(root):
    for build,sub in [('routed','meter'),('local','local')]:
        names=sorted((root/sub).glob('*.rpt'))
        assert len(names)==(36 if build=='routed' else 9)
        for path in names:yield from collect(path,build)

if __name__=='__main__':
    data=list(parse(Path(sys.argv[1])))
    assert len(data)==294
    save(HERE/'power.csv',data)
    pulses=[]
    for build,load in [('routed',75),('local',30)]:
        for tag in ('enable','flop'):
            report=Path(sys.argv[1])/'pulse'/build/tag/f'packer.TT.{load}.rpt'
            for row in collect(report,build):
                if row['method']!='vcd_clock' or row['mode']!='random':continue
                old=pick(HERE/'power.csv',build=build,top='packer',corner='TT',load_fF=load,
                         method='vcd_clock',mode='random')
                raw=float(old['total_mW'])
                pulses.append(dict(build=build,delayed_1ps=tag,raw_mW=raw,rerun_mW=row['total_mW'],
                                    delta_uW=1000*(row['total_mW']-raw),rerun_pJ_MAC=row['increment_pJ_MAC']))
    save(HERE/'pulse.csv',pulses)
