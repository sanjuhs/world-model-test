"""Combine disjoint boundaries. All steady power is in W, energy columns explicitly labeled."""
from architectures import rows,save,FRAME
from math import isclose

def one(table,**filters):
    r,=[x for x in table if all(x[k]==str(v) for k,v in filters.items())]
    return r


def check_timing():
    ports=rows('digital/interfaces.csv')
    digital=rows('digital/eco.csv')
    for file in ('handoff','slow','fixed'):
        for r in rows(f'clock/{file}.csv'):
            corner='tt' if file=='handoff' else 'ss'
            rate=r['gbps']
            p=one(ports,corner=corner,design='eco')
            d=one(digital,corner=corner,rate_Gbps=rate,traffic='random',duty=1)
            if r['before_rise_ps']:
                setup=float(r['before_rise_ps'])-float(p['rx_setup_ps'])
                hold=float(r['after_rise_ps'])-float(p['rx_hold_ps'])
            else:
                setup=hold=None
            ok=int(r['pass_screen']=='1' and setup is not None and min(setup,hold)>=0 and d['timing_ok']=='1')
            tap=401 if file=='slow' else 0 if r['mode']=='direct_sel' else 207
            yield dict(run=file,corner=corner,lane_Gbps=rate,pF=r['pF'],traffic=r['traffic'],
                select_after_TX_ps=tap,tx_output_ps=tap+int(r['cq_ps']),phase_ps=r['phase_ps'],
                clock_launch_after_TX_ps=tap+float(r['launch_ps']),analog_screen=r['pass_screen'],
                rx_setup_margin_ps=setup,rx_hold_margin_ps=hold,
                core_timing=d['timing_ok'],combined_screen=ok,sha256=r['sha256'])


def parts():
    # Main TT comparison uses matched early/late arrival endpoints, and late endpoint energy.
    table=rows('clock/handoff.csv')
    timing=list(check_timing())
    digi=rows('digital/eco.csv')
    for rate in (1,2):
        def find(t,cq=203):
            a=one(table,mode='delayed_sel',phase_ps=250,pF=.8,traffic=t,gbps=rate,cq_ps=cq)
            status=one(timing,sha256=a['sha256'])
            assert status['combined_screen']==1
            return a
        find('random',50)
        idle=find('zero')
        for t in ('random','quantized'):
            a=find(t)
            for duty in (425/640,1):
                d=one(digi,corner='tt',rate_Gbps=rate,traffic=t,duty=duty)
                assert d['timing_ok']=='1'
                raw=512*rate
                payload=raw*duty
                assert isclose(float(d['payload_Gbps'])*16,payload)
                # Zero traffic costs local comparator, mux and clock energy.
                # A unit of fJ/bit times a Gbit/s is one microwatt.
                def mix(*fields):
                    return raw/1e6*sum(duty*float(a[k])+(1-duty)*float(idle[k]) for k in fields)
                logic=16*float(d['total_mW'])/1000
                total=mix('active_fJ')+logic
                yield dict(lane_Gbps=rate,traffic=t,duty=duty,payload_Gbps=payload,
                    analog_on_fJ=a['active_fJ'],analog_zero_fJ=idle['active_fJ'],
                    digital_W=logic,serializer_W=mix('mux_core_fJ'),tx_core_W=mix('tx_core_fJ'),
                    tx_wire_W=mix('tx_io_fJ'),rx_ref_W=mix('rx_core_fJ','vref_fJ'),
                    rx_local_clock_W=mix('rx_clk_fJ'),forward_clock_W=mix('clock_fJ'),
                    low_rail_W=mix('tx_io_fJ','forward_wire_fJ'),reader_W=total,
                    reader_pJ_payload_bit=1000*total/payload,raw_weight_ceiling_8B_tps=payload/34)


def full(parts):
    prev=rows('../reader-optimization/data/system.csv')
    extras=('dense_W','attention_W','ROM_W','KV_W','misc_W','common_W','buffers_W','reserve_W')
    for x in parts:
        if x['payload_Gbps']!=340:
            continue
        pat='correlated' if x['traffic']=='quantized' else 'random'
        for pairs in (1,2):
            old=one(prev,design='light_reduced',traffic=pat,lanes_per_clock=32,IO_V=1.08,
                    macro='256x128',buffer_pairs=pairs)
            fixed={k:float(old[k]) for k in extras}
            for io in (.9,.6,.25):
                # 25% is the ideal ratio for a 1.2-to-.30 V linear drop.
                for rom in (.3,.6,1.):
                    fixed['ROM_W']=rom*340/1000
                    base=sum(fixed.values())+x['reader_W']
                    p=(base-x['low_rail_W'])/.9+x['low_rail_W']/io
                    headroom=(1-p)*.9
                    yield dict(traffic=pat,buffer_pairs=pairs,IO_efficiency=io,core_efficiency=.9,
                        ROM_pJ_bit=rom,**fixed,low_rail_subset_W=x['low_rail_W'],reader_W=x['reader_W'],
                        rails_W=base,input_W=p,input_mJ_token=100*p,remaining_extra_core_W=headroom,
                        max_unaccounted_nW_per_KiB_at_4p25GB=headroom*1024/4.25,
                        previous_input_W_if_ROM_0p3_IO_90=old['scenario_input_W'])


def fast(parts):
    # Active timing and power at TT, repeated 32-lane groups. Minimum work
    # charged at the continuous operating point, not a throttled power prediction.
    for r in rows('partial_energy.csv'):
        for speed in (1,2):
            t='quantized' if r['traffic']=='correlated' else 'random'
            entry=one_local(parts,t,speed)
            n=float(r['main_weight_Gbps'])
            fee=entry['reader_pJ_payload_bit']*n/(1000*FRAME)
            compute=float(r['MAC_W'])
            buf=float(r['buffer_dynamic_W'])
            yield dict(model_B=r['model_B'],tps=r['tokens_s'],traffic=t,lane_Gbps=speed,
                proposals=r['proposals'],acceptance=r['conditional_acceptance'],
                main_weight_Gbps=n,reader_W=fee,active_MAC_W=compute,one_buffer_W=buf,
                active_MAC_plus_reader_W=compute+fee,active_MAC_plus_reader_plus_buffer_W=compute+fee+buf,
                no_buffer_plus_ROM_0p3_W=compute+fee+n*.3/1000)


def one_local(records,t,speed):
    r,=[r for r in records if r['traffic']==t and r['lane_Gbps']==speed and r['duty']==1]
    return r


if __name__=='__main__':
    save('screen.csv',check_timing())
    reader=save('reader.csv',parts())
    system=save('system.csv',full(reader))
    save('fast_cost.csv',fast(reader))
    for r in system:
        if r['IO_efficiency']==.9 and r['ROM_pJ_bit']==.3:
            print(r['traffic'],r['buffer_pairs'],r['reader_W'],r['input_W'],r['remaining_extra_core_W'])
