"""Capacity, wake policy and ROM-only event accounting for the cadence tables."""
from math import ceil,pi
from schedule import read,save,request,FRAME,DEPTH,PERIODS,READ_AHEAD

ETA=.90
BANKS=6
PAIRS=BANKS//2


def identity(r):
    return tuple(int(r[k]) for k in ('model_B','groups','period'))


def eligible(r):
    return int(r['period']) in PERIODS and r['guard']=='32' and r['layout']=='ordered'


def inventory():
    corners=read('limits.csv')
    a=float(corners[0]['area_mm2'])
    for r in read('../cadence/passes.csv'):
        if not eligible(r):
            continue
        model,g,p=identity(r)
        n=int(r['trios'])
        slots=3*n
        frames=slots*g
        assert int(r['padded_weights'])==frames*4096
        for fmt,b in FRAME.items():
            lines=ceil(b*slots/16)
            sets=ceil(lines/(PAIRS*DEPTH))
            banks=BANKS*sets*g
            # For sequential streaming, the shortest set interval occurs in
            # uninterrupted trios. Projection barriers can only extend it.
            starts=[2*request(j*PAIRS*DEPTH,p,fmt,PAIRS)[0] for j in range(sets)]
            spacing=min(b-a for a,b in zip(starts,starts[1:]))
            assert spacing>6*g+16
            touched=2*(PAIRS*(sets-1)+min(PAIRS,lines-(sets-1)*PAIRS*DEPTH))*g
            # All six are awakened, even if the final set is partially empty.
            assert touched<=banks and (banks-touched)<=4*g
            yield dict(model_B=model,groups=g,period=p,packing=fmt,trios=n,frames=frames,
                weight_slots=frames*4096,logical_weights=int(r['logical_weights']),
                weight_B=frames*2048,scale_B=frames*128,trailer_B=frames*16,mask_B=frames,
                aligned_pad_B=frames*(b-2193),group_end_pad_B=(lines*16-slots*b)*g,
                stored_B=frames*b,read_B=lines*16*g,reads64=lines*2*g,wire_B=frames*2208,
                sets_per_group=sets,macros=banks,touched=touched,capacity_B=banks*16384,
                unused_B=banks*16384-lines*16*g,area_mm2=banks*a,disc_pct=banks*a/(pi*60**2)*100,
                train_issue_GBs=lines*16*g/(n*p*6),peak_issue_GBs=g*8,
                min_set_spacing_ns=spacing,active_banks=6*g,max_awake=12*g,wakes_per_pass=banks)


def energy(inventories):
    cost={identity(r):r for r in read('../cadence/cost.csv') if eligible(r) and
          r['front']=='predictive' and r['control']=='local' and r['mode']=='random'
          and r['clocks']=='on' and r['sink']=='parallel'}
    assert len(cost)==18
    c=next(r for r in read('limits.csv') if r['corner']=='TT1P2V85CCTYP')
    hot=next(r for r in read('limits.csv') if r['corner']=='SS1P08V125CCMAX')
    for row in inventories:
        model,g,p=identity(row)
        r=cost[model,g,p]
        tps,tokens,rail=[float(r[k]) for k in ('tps','tokens_pass','input_W')]
        passes=tps/tokens
        baseline=2193*row['frames']
        old_dynamic=baseline/8*float(c['dynamic_pJ_read'])*1e-12*passes
        old_retention=baseline*1e-9*5/1024
        assert abs(old_dynamic*1000/ETA-float(r['ROM_mW']))<1e-5
        assert abs((old_retention+.1)*1000/ETA-float(r['common_mW']))<1e-5
        banks=row['macros']
        reads=row['reads64']
        event=reads*float(c['dynamic_pJ_read'])*1e-9
        ss_event=reads*float(hot['dynamic_pJ_read'])*1e-9
        clk=reads*float(c['clk_fF'])*1e-3*1.2**2*1e-9
        dyn=(event+clk)*passes
        for h in read('../overlap/width.csv'):
            width=int(h['parallel'])
            if width not in (640,896,1024):
                continue
            assert h['temp_C']=='85' and h['virtual_pF']=='10' and h['stack']=='2'
            assert float(h['read_pJ'])==float(c['dynamic_pJ_read'])
            # Upper allowance for leakage: keep one six-bank set enabled
            # throughout decoding and charge extra standby in each handoff.
            # Give a serial wake train 1ns per island and 16ns of overlap.
            active=6*g
            fraction=(6*g+16)*row['sets_per_group']*passes*1e-9
            assert 0<fraction<1
            warm=active*fraction
            standby_uW=float(h['awake_standby_uW'])
            off=(banks-active-warm)*float(h['sleep_uW'])*1e-3
            leak=active*float(h['enabled_uW'])*1e-3
            pre=warm*standby_uW*1e-3
            wake=banks*float(h['total_wake_pJ'])*1e-9
            rom=dyn+wake*passes+leak+pre+off  # mW at macro rail
            standby=(banks-active)*float(c['standby_uW'])*1e-3+leak
            observed=rail+(rom/1000-old_dynamic-old_retention)/ETA
            yield dict(model_B=model,groups=g,period=p,packing=row['packing'],parallel=width,
                tokens_pass=tokens,tps=tps,passes_s=passes,read_GBs=passes*row['read_B']*1e-9,
                tt_read_mJ_pass=event,ss_hot_read_mJ_pass=ss_event,clk_pin_mJ_pass=clk,
                wake_mJ_pass=wake,read_mW=event*passes,clk_pin_mW=clk*passes,
                wake_mW=wake*passes,enabled_mW=leak,prewarm_mW=pre,sleep_mW=off,
                standby_instead_mW=standby,ROM_rail_mW=rom,ROM_rail_mJ_token=rom/tps,
                wake_uJ_token=1000*wake/tokens,ROM_input_mW=rom/ETA,
                old_dynamic_input_mW=1000*old_dynamic/ETA,old_retention_input_mW=1000*old_retention/ETA,
                cadence_input_W=rail,replaced_input_W=observed,
                no_sleep_input_W=rail+((dyn+standby)/1000-old_dynamic-old_retention)/ETA)


def wakes(groups):
    for h in read('../overlap/width.csv'):
        for g in sorted(groups):
            # Offset measured before the first ROM read, ten nanoseconds before TX.
            for strategy in ['sync','local4','serial']:
                events=[]
                for i in range(g):
                    for b in range(6):
                        if strategy=='sync':
                            t=-8
                        elif strategy=='local4':
                            t=-32+4*b+i%4
                        else:
                            t=-(6*g+8)+b*g+i
                        events.append(t)
                sched=sorted(set(events))
                assert sched[-1]<=-8
                count=max(events.count(t) for t in sched)
                yield dict(groups=g,parallel=int(h['parallel']),policy=strategy,awake_target=6*g,
                    TX_lead_ns=2*READ_AHEAD-sched[0],last_wake_to_read_ns=-sched[-1],simultaneous=count,
                    isolated_peak_mA=float(h['wake_peak_mA']),
                    coincident_proxy_A=count*float(h['wake_peak_mA'])*1e-3,
                    read_pulse_proxy_A=2*g*6.888e-3,
                    wake_only_first_set_nJ=6*g*float(h['total_wake_pJ'])*1e-3,
                    extra_if_no_prefetch_ns=max(0,2*READ_AHEAD-sched[0]-8))


def startup(inv,powers):
    proj=[r for r in read('../cadence/projections.csv') if eligible(r)]
    for r in inv:
        if r['packing']!='dense':
            continue
        key=identity(r)
        model,g,period=key
        work=[q for q in proj if identity(q)==key]
        t=next(v for v in powers if identity(v)==key and v['parallel']==896 and v['packing']=='dense')
        assert sum(int(a['trios'])*int(a['repeats']) for a in work)==r['trios']
        fill=min(int(a['fill_cycles']) for a in work)*6
        # With no prefetch, a cold first set and serial replacements each need
        # 6g wake slots + eight ns reserve + five 2 ns read-ahead ticks.
        lead=6*g+8+2*READ_AHEAD
        # Preserve all existing dispatch and link wake costs. A deliberately
        # pessimistic alternative stops before each stripe, including the first.
        per_pass=1e9/t['passes_s']
        yield dict(model_B=model,groups=g,period=period,serial_TX_lead_ns=lead,
            min_fill_ns=fill,fill_slack_ns=fill-lead,
            replacement_slack_ns=r['min_set_spacing_ns']-lead,
            serial_cold_start_per_pass_tps=t['tokens_pass']*1e9/(per_pass+lead),
            stop_every_set_tps=t['tokens_pass']*1e9/(per_pass+lead*r['sets_per_group']),
            hidden_tps=t['tps'])


if __name__=='__main__':
    inv=list(inventory())
    save('capacity.csv',inv)
    powers=list(energy(inv))
    save('energy.csv',powers)
    save('startup.csv',startup(inv,powers))
    save('wakes.csv',wakes({x['groups'] for x in inv}))
