"""Assemble paired control and translated per-group estimates. Keep rails distinct."""
from hashlib import sha256
import csv
from dataclasses import replace
import numpy as np
from cells import HERE,save,a
from channel import params

DIGITAL=HERE.parent/'predictive/reader'
ANALOG=HERE.parent/'analog'

def read(path,**filters):
    with path.open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in filters.items())]

def only(path,**filters):
    r,=read(path,**filters)
    return r

def paired():
    old_names={('tt','random'):'tt_ports_long',('tt','quantized'):'tt_ports_quant_long',
               ('ss','random'):'tune_random',('ss','quantized'):'tune_quantized',
               ('tt','idle'):'tt_idle'}
    for row in read(HERE/'array.csv'):
        tag=row['corner']
        mode=row['pattern']
        new=float(row['total_fJ'])
        quiet=mode=='idle'
        code=old_names[tag,mode]
        ctl=only(ANALOG/('idle.csv' if quiet else 'handoff.csv'),name=code)
        count=int(ctl['checked'])
        old=float(ctl['total_fJ'])
        assert int(row['raw_bits'])==count
        c=replace(params(tag),pattern=mode,nbytes=1 if quiet else 2)
        bits=np.zeros((8,32),dtype=int) if quiet else a.payload(c)
        source=a.deck(c,bits)
        if quiet:
            source=source.replace('PWL(0 0.0)','0')
        assert sha256(source.encode()).hexdigest()==ctl['sha256']
        assert int(np.sum(bits!=np.roll(bits,4,axis=0)))==int(row['toggles'])
        yield dict(corner=tag,pattern=mode,control=code,wire_slots=count,
                   toggles=row['toggles'],old_fJ=old,new_fJ=new,delta_fJ=new-old,
                   total_mW=new*.064,delta_mW=(new-old)*.064,
                   old_tx_fJ=ctl['tx_mux_fJ'],new_tx_fJ=float(row['tx_mux_fJ'])+float(row['tx_lo_fJ']),
                   old_rx_fJ=ctl['rx_core_fJ'],new_rx_fJ=float(row['rx_core_fJ'])+float(row['rx_lo_fJ']),
                   timing_pass=None if quiet else row['wide_ok'])

def check_cells():
    # Approximate active overhead from isolated, alternating two-state tests.
    # This omits changed driving loads in the SR latch and mux timing effects.
    def cell(dir,v,c):
        return float(only(HERE/'cells.csv',direction=dir,variant=v,pvt=c)['total_fJ_edge'])
    for r in paired():
        if r['pattern']=='idle':
            continue
        c=r['corner']
        toggles=int(r['toggles'])/r['wire_slots']
        tx=(cell('up','stack',c)-cell('up','reference',c))*toggles
        rx=(cell('down','boost',c)-cell('down','reference',c))*toggles
        yield dict(corner=c,pattern=r['pattern'],toggle_fraction=toggles,
                   from_cells_tx_fJ=tx,from_array_tx_fJ=r['new_tx_fJ']-float(r['old_tx_fJ']),
                   from_cells_rx_fJ=rx,from_array_rx_fJ=r['new_rx_fJ']-float(r['old_rx_fJ']),
                   from_cells_total_fJ=tx+rx,from_array_total_fJ=r['delta_fJ'],
                   underestimate_fraction=1-(tx+rx)/r['delta_fJ'])


def groups(use_encoded=False):
    # Dynamic terms are interpolated from a separate, always-on cyclic analog run.
    # An active frame occupies 138 of 138 or 196 clocks, including framing.
    data={x['pattern']:x for x in paired() if x['corner']=='tt'}
    q=data['idle']
    if use_encoded:
        for mode in ('random','quantized'):
            z=only(HERE/'encoded.csv',corner='tt',pattern=mode)
            assert int(z['raw_bits'])==data[mode]['wire_slots']
            data[mode].update(new_fJ=float(z['total_fJ']),toggles=z['toggles'],timing_pass=z['wide_ok'])
    def endpoint(build,cap,period,pattern):
        r=only(DIGITAL/'power.csv',build=build,load_fF=cap,period=period,mode=pattern)
        assert int(r['all_corners_ok'])
        return float(r['total_mW'])
    for period in (138,196):
        for mode in ('quiet','random','quantized'):
            idle=mode=='quiet'
            r=q if idle else data[mode]
            duty=0 if idle else 138/period
            analog=.064*(q['new_fJ']+(r['new_fJ']-q['new_fJ'])*duty)
            old=.064*(q['old_fJ']+(r['old_fJ']-q['old_fJ'])*duty)
            tx=endpoint('tx',5,period,mode)
            original=endpoint('tx',2,period,mode)
            rx=endpoint('both',30,period,mode)
            gbps=0 if idle else 64*136/period
            total=tx+rx+analog
            if idle: floor=total
            activity=only(DIGITAL/'activity.csv',build='tx',period=period,mode=mode)
            yield dict(period=period,mode=mode,payload_Gbps=gbps,active_fraction=duty,
                       tx_mW=tx,rx_mW=rx,analog_mW=analog,total_mW=total,
                       old_analog_mW=old,analog_delta_mW=analog-old,tx_load_delta_mW=tx-original,
                       combined_delta_mW=(analog-old)+(tx-original),
                       full_pJ_payload_bit=total/gbps if gbps else None,
                       incremental_pJ_payload_bit=(total-floor)/gbps if gbps else None,
                       analog_edge_fraction=float(r['toggles'])/r['wire_slots'],
                       gate_edges_per_frame_slot=int(activity['output_flips'])/(12*138*128),
                       tt_timing=r['timing_pass'])

def pins():
    rates={r['layer']:float(r['fF_um']) for r in read(DIGITAL.parent/'physical/handoff.csv')}
    for tag in ('tt','ss','ff'):
        tx=only(DIGITAL/'timing.csv',build='tx',corner=tag.upper(),load_fF=5)
        rx=read(DIGITAL/'inputs.csv',build='both',corner=tag.upper())
        guard=only(DIGITAL/'guard.csv',build='both',corner=tag.upper(),latest_ps=500,input_slew_ps=100)
        stack=read(HERE/'sizing.csv',direction='up',pvt=tag,variant='stack')
        assert len(rx)==4 and len(stack)==9
        assert tx['sta_ok']==guard['passed']=='1'
        cap=max(float(r['input_max_fF']) for r in stack)
        sink=max(float(r['max_fF']) for r in rx)
        yield dict(corner=tag,tx_load_fF=5,tx_equiv_max_fF=cap,tx_balance_fF=5-cap,
                   tx_arrival_min_ps=tx['arrival_min_ps'],tx_arrival_max_ps=tx['arrival_max_ps'],
                   tx_slew_max_ps=tx['slew_max_ps'],rx_load_fF=10,rx_sink_max_fF=sink,
                   rx_balance_fF=10-sink,
                   tx_M4_um=(5-cap)/rates['M4'],tx_M7_um=(5-cap)/rates['M7'],
                   rx_M4_um=(10-sink)/rates['M4'],rx_M7_um=(10-sink)/rates['M7'],
                   rx_wide_setup_ps=guard['setup_ps'],rx_wide_hold_ps=guard['hold_ps'])

if __name__=='__main__':
    save(HERE/'pins.csv',list(pins()))
    save(HERE/'paired.csv',list(paired()))
    save(HERE/'group.csv',list(groups()))
    save(HERE/'check_cells.csv',list(check_cells()))
    save(HERE/'encoded_group.csv',list(groups(True)))
