"""Reduce each effective input charge observation and check launch windows."""
from statistics import mean
from gearbox import HERE,BOUNDARY,read,only,save,LIMITS

def limits():
    ports=HERE.parent/'gear/ports.csv'
    for tag in ('tt','ss'):
        for p,(low,high,slew) in enumerate(LIMITS[tag]):
            options=[only(ports,build=b,corner=tag,load_fF=5,port=f'tx_data[{p}]') for b in ('g15','g30')]
            early=min(float(r['early_ns']) for r in options)*1000
            late=max(float(r['late_ns']) for r in options)*1000
            slow=max(float(r['slew_max_ns']) for r in options)*1000
            assert low<=early+1e-6 and high>=late-1e-6 and slew>=slow-1e-6,(tag,p,early,late,slow)
            yield dict(corner=tag,phase=p,first_ps=early,last_ps=late,slew_max_report_ps=slow,
                       input_first_ps=low,input_last_ps=high,applied_min_slew_ps=slew/2,
                       applied_max_slew_ps=slew,latest_full_ps=high+slew/.8,
                       before_select_ps=1000-high-slew/.8)

def summarize():
    data=HERE/'charge.csv'
    for tag in ('tt','ss'):
        for p in range(4):
            for factor in (.5,1.):
                obs=read(data,corner=tag,phase=p,derate=f'{factor:g}')
                rise=[float(r['effective_fF']) for r in obs if r['change']=='1']
                fall=[float(r['effective_fF']) for r in obs if r['change']=='-1']
                assert len(rise)==len(fall)>0
                maximum=max(rise+fall)
                yield dict(corner=tag,phase=p,derate=factor,slew_30_70_ps=obs[0]['slew_30_70_ps'],
                           rising=len(rise),falling=len(fall),rise_mean_fF=mean(rise),fall_mean_fF=mean(fall),
                           min_input_fF=min(rise+fall),max_input_fF=maximum,remaining_fF=5-maximum)

def difference():
    for r in read(HERE/'channel.csv'):
        old=only(BOUNDARY/'encoded.csv',corner=r['corner'],pattern=r['pattern'])
        delta=float(r['total_fJ'])-float(old['total_fJ'])
        tx=float(r['tx_mux_fJ'])-float(old['tx_mux_fJ'])-float(old['tx_lo_fJ'])
        yield dict(corner=r['corner'],pattern=r['pattern'],translated_fJ=old['total_fJ'],
                   unshifted_tx_fJ=r['total_fJ'],delta_fJ=delta,tx_mux_delta_fJ=tx,
                   other_rails_delta_fJ=delta-tx,full_mW=float(r['total_fJ'])*.064,
                   delta_mW_138=delta*.064,delta_mW_163=delta*.064*138/163,
                   delta_mW_196=delta*.064*138/196,margin_change_mV=float(r['margin_mV'])-float(old['margin_mV']))

if __name__=='__main__':
    for f,proc in [('launch',limits),('loads',summarize),('delta',difference)]:
        save(HERE/(f+'.csv'),list(proc()))
