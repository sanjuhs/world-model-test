"""RX port timing in the quarter-rate deck. Also try exact STA bounds."""
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import numpy as np
import array32 as a

# Conservative envelope from the worst paths of the four phases.
BOUNDS = {'tt': (160.04,611.45), 'ss': (243.068,443.975)}


def cases():
    for prefix, base, lo, hi, phase in [('tt', a.TT,300,401,475),('ss',a.SS,528,699,675)]:
        common=replace(base, name=prefix+'_ports', earliest_ps=lo,latest_ps=hi,sample_ps=phase)
        yield common
        yield replace(common,name=prefix+'_ports_quant',pattern='quantized')
        yield replace(common,name=prefix+'_ports_reverse',offset_mV=-25)
    yield replace(a.SS,name='ss_adjust',earliest_ps=528,latest_ps=699,sample_ps=725)
    yield replace(a.SS,name='ss_short',earliest_ps=528,latest_ps=699,sample_ps=625)


def crossings(t,x,level):
    """Interpolate all crossings of the chosen fraction of the supply."""
    idx=np.flatnonzero((x[:-1] >= level)!=(x[1:] >= level))
    return t[idx] + (level-x[idx])*(t[idx+1]-t[idx])/(x[idx+1]-x[idx])


def timing(c,bits,w):
    # Each port must stay at its previous value until its hold deadline and reach
    # the new value before its setup deadline. Identify all intervening edges.
    n=c.lanes
    t=w[:,0]*1e12
    q=w[:,13+n:]/c.core
    start=a.PRE + a.UI*a.WARM
    levels=np.arange(len(bits))
    launch=start+a.UI*levels+c.sample_ps+a.skew(c,levels)
    prior=launch[3::4]+c.capture_ps-4*a.UI
    lo,hi=BOUNDS[c.corner]
    rows=[]
    for p in range(4):
        hits=[]
        slews=[]
        guard=[]
        glitches=0
        missing=0
        edge_count=0
        for j in range(n):
            x=q[:,p*n+j]
            by_level=[crossings(t,x,level) for level in (.25,.30,.50,.70,.75)]
            for group, idx in enumerate(range(p,len(bits),4)):
                begin=launch[idx]
                finish=begin+4*a.UI
                ref=prior[group]+p*a.UI
                changes=[v[(v>=begin)&(v<finish)]-ref for v in by_level]
                toggle=int(bits[idx,j] != bits[idx-4,j])
                glitches += int(any(len(v)>toggle for v in changes))
                missing += int(any(len(v)<toggle for v in changes))
                edge_count += toggle
                if toggle and all(len(v)==1 for v in changes):
                    hits.append(changes[2][0])
                    slews.append(abs(changes[1][0]-changes[3][0]))
                    guard.extend([changes[0][0],changes[4][0]])
        if not hits:
            raise RuntimeError(f'phase {p} has no observable changes')
        rows.append(dict(name=c.name,phase=p,expected_edges=edge_count,
                         missing=missing,extra=glitches,
                         first_ps=min(hits),last_ps=max(hits),slew_ps=max(slews),
                         guarded_first_ps=min(guard),guarded_last_ps=max(guard)))
    # Also compare each phase only to its own ports. The common intersection
    # used below is intentionally more conservative for cross-phase comparisons.
    with (a.HERE.parent/'digital/ports.csv').open() as f:
        limits={int(x['phase']):x for x in csv.DictReader(f) if x['corner']==c.corner}
    assert max(float(x['rx_min_normalized_ps']) for x in limits.values()) == lo
    assert min(float(x['rx_max_normalized_ps']) for x in limits.values()) == hi
    for d in rows:
        row=limits[d['phase']]
        phase_lo=float(row['rx_min_normalized_ps'])
        phase_hi=float(row['rx_max_normalized_ps'])
        d.update(phase_setup_ps=phase_hi-d['last_ps'], phase_hold_ps=d['first_ps']-phase_lo,
                 phase_guard_setup_ps=phase_hi-d['guarded_last_ps'],
                 phase_guard_hold_ps=d['guarded_first_ps']-phase_lo)
    first=min(d['first_ps'] for d in rows)
    last=max(d['last_ps'] for d in rows)
    lower=min(d['guarded_first_ps'] for d in rows)
    upper=max(d['guarded_last_ps'] for d in rows)
    extra=sum(d['extra'] for d in rows)
    missing=sum(d['missing'] for d in rows)
    slew=max(d['slew_ps'] for d in rows)
    return dict(first_ps=first,last_ps=last,slew_ps=slew,extra=extra,missing=missing,
                low_limit_ps=lo,high_limit_ps=hi,hold_slack_ps=first-lo,
                setup_slack_ps=hi-last, earliest_capture_ps=c.capture_ps+last-hi,
                latest_capture_ps=c.capture_ps+first-lo,
                guarded_earliest_ps=c.capture_ps+upper-hi,
                guarded_latest_ps=c.capture_ps+lower-lo), rows


def run_idle(c,cache):
    # Keep the complete phase tree and the same lane circuitry active, park the
    # digital data pins. No payload bits are credited in clock-on idle.
    import subprocess, tempfile, re, hashlib
    b=np.zeros((8,c.lanes),dtype=int)
    s=a.deck(c,b).replace('PWL(0 0.0)','0')
    with tempfile.TemporaryDirectory(prefix='hwm-idle-') as t:
        path=Path(t)
        a.base.prepare(cache,path)
        (path/'idle.sp').write_text(s)
        result=subprocess.run(['ngspice','-b','idle.sp'],cwd=t,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,timeout=3600)
        if result.returncode or not (path/'wave.dat').is_file() or 'aborted' in result.stdout.lower():
            raise RuntimeError(result.stdout[-1800:])
        w=np.loadtxt(path/'wave.dat')
    if w.shape[1] != 13+5*c.lanes or not np.isfinite(w).all() or np.any(np.diff(w[:,0])<=0):
        raise ValueError('bad waveform')
    warning=' | '.join(sorted(set(re.findall(r'Warning:.*',result.stdout))))[:250]
    return b,w,warning,hashlib.sha256(s.encode()).hexdigest()


def idle_cases():
    for c in cases():
        if c.name.endswith('_ports'):
            yield replace(c,name=c.corner+'_idle',pattern='idle')


def confirm_cases():
    for c in cases():
        if c.name.endswith(('_ports','_ports_quant')):
            yield replace(c,name=c.name+'_long',nbytes=2)


def tuned_cases():
    for sign in (1,-1):
        for c in confirm_cases():
            if c.corner=='ss':
                tag='_flip' if sign<0 else ''
                yield replace(c,name='tune_'+c.pattern+tag,offset_mV=sign*25,sample_ps=665)


def capture_time(c):
    # Sample times are relative to the actual phase-3 reference edge, before
    # local buffering. Capture phase is a measurement, not a driven circuit node.
    return 400 if c.corner=='tt' else 540


def measured(c,b,w,warning,deck_hash):
    # Evaluate both original 400 ps and chosen consumer phase on identical waves.
    active = replace(c,capture_ps=capture_time(c))
    r=a.analyze(active,b,w,warning,deck_hash)
    if c.pattern=='idle':
        r['payload_bits']=0
        return r,[],[]
    d,by_phase=timing(active,b,w)
    before=a.analyze(c,b,w,warning,deck_hash)
    d['guard_hold_ps']=d['guarded_latest_ps']-active.capture_ps
    d['guard_setup_ps']=active.capture_ps-d['guarded_earliest_ps']
    d['pass_interface']=int(r['pass_screen'] and d['hold_slack_ps']>=0 and d['setup_slack_ps']>=0
                            and d['missing']==0 and d['extra']==0 and d['slew_ps']<=50)
    d['guard_at_400']=before['guard_errors']
    d['errors_at_400']=before['errors']
    d['setup_slack_at_400_ps']=400-d['earliest_capture_ps']
    d['hold_slack_at_400_ps']=d['latest_capture_ps']-400
    trace=[]
    if c.name.endswith('_ports'):
        start=a.PRE+a.WARM*a.UI
        # Native transient points. Phase zero and phase three on lane zero.
        for x in w[(w[:,0]*1e12>=start) & (w[:,0]*1e12<start+len(b)*a.UI)]:
            trace.append(dict(name=c.name,ps=x[0]*1e12-start,ref_mV=x[8]*1000,
                              ck0_V=x[9],ck3_V=x[12],pad0_mV=x[13]*1000,
                              out0_V=x[13+c.lanes],out3_V=x[13+c.lanes*4]))
    return {**r,**d},by_phase,trace


def save(out,name,rows):
    with (out/name).open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f'{v:.9g}' if isinstance(v,float) else v for k,v in r.items()})


def archive(out,records):
    records=list(records)
    out.mkdir(exist_ok=True,parents=True)
    save(out,'handoff.csv',[r for r,_,_ in records if r['pattern']!='idle'])
    save(out,'byphase.csv',[d for _,ph,_ in records for d in ph])
    save(out,'idle.csv',[r for r,_,_ in records if r['pattern']=='idle'])
    save(out,'sample.csv',[p for _,_,points in records for p in points])


def all_cases():
    return [a.TT,a.SS,*cases(),*confirm_cases(),*tuned_cases(),*idle_cases()]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',type=Path,default=Path('/tmp/hwm-analog'))
    parser.add_argument('--out',type=Path,default=Path('runs/ports'))
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    a.base.fetch(args.models)

    def run(c):
        simulate = run_idle if c.pattern=='idle' else a.simulate
        values=measured(c,*simulate(c,args.models))
        print(c.name,values[0]['total_fJ'],values[0].get('pass_interface'),flush=True)
        return values

    with ThreadPoolExecutor(args.workers) as pool:
        archive(args.out,pool.map(run,all_cases()))


if __name__=='__main__':
    main()
