"""Stress the storage budget with the small macro as an island proxy."""
import csv,math
from header import HERE,save

B=16384
EFF=136/137
# One 32-lane group consumes 128 body bits per 2 ns. Two 64-bit macros
# deliver that word and a second pair takes the next cycle. A paused
# or precharged set can be kept ready while serving the current set.
def project(h,model,tps,groups,active,sets,regions=1):
    size=model*4.25e9/8
    macros=math.ceil(size/B)
    # Whole islands touched, assuming packed contiguous data and exact active count.
    used=min(math.ceil(active*4.25e9/8/B),macros)
    awake=min(macros,4*groups)
    warm=min(macros-awake,awake*(sets-1))
    bits=active*4.25e9*tps
    enabled,standby,gated=[float(h[k])*1e-6 for k in ('enabled_uW','standby_uW','sleep_uW')]
    on=awake*enabled
    pre=warm*standby
    off=(macros-awake-warm)*gated
    wake=used*tps*float(h['total_wake_pJ'])*1e-12
    dynamic=bits*float(h['read_pJ'])/64e12
    period_ns=8192
    inrush=float(h['wake_peak_mA'])*1e-3
    peak=math.ceil(awake/regions)
    return dict(model_B=model,active_B=active,tps=tps,temp_C=h['temp_C'],groups=groups,sets=sets,
        parallel=h['parallel'],stack=h['stack'],virtual_pF=h['virtual_pF'],macros=macros,
        active_macros=awake,prewarmed_macros=warm,asleep_fraction=1-(awake+warm)/macros,
        min_ungated_standby_W=macros*standby,ungated_enabled_W=macros*enabled,
        enabled_W=on,prewarmed_W=pre,sleep_W=off,wake_W=wake,
        static_and_wake_W=on+pre+off+wake,dynamic_internal_W=dynamic,
        subtotal_W=on+pre+off+wake+dynamic,body_Gbps=bits*1e-9,
        link_ceiling_Gbps=64*EFF*groups,within_raw_rate=int(64e9*EFF*groups>=bits),
        cold_events_per_s=used*tps,stagger_regions=regions,
        simultaneous_wake_A=peak*inrush,stagger_span_ns=regions*4,
        within_lead=int(4*regions<period_ns and sets>=2),
        read_min_V=h['read_min_V'],pass_proxy=h['pass_proxy'])


def rows():
    with (HERE/'headers.csv').open() as f:
        headers=list(csv.DictReader(f))
    for h in headers:
        if (h['parallel'],h['stack']) not in [('256','1'),('512','2'),('640','2')]:
            continue
        for model,active in ((8,8),(14,14),(8,2),(14,2)):
            for tps in (10,100,150):
                groups=16 if tps==10 else math.ceil(active*4.25*tps/(64*EFF*.85))
                for sets in (1,2):
                    for regions in sorted({1,64,4*groups}):
                        yield project(h,model,tps,groups,active,sets,regions)


if __name__=='__main__':
    table=list(rows())
    save('capacity.csv',table)
    for r in table:
        if r['parallel']=='512' and r['stack']=='2' and r['virtual_pF']=='10' and r['active_B']==r['model_B'] and r['sets']==2 and r['stagger_regions']==4*r['groups']:
            print(*(r[k] for k in ['model_B','tps','temp_C','groups','macros']),
                *(round(r[k],5) for k in ['ungated_enabled_W','min_ungated_standby_W','static_and_wake_W','wake_W','dynamic_internal_W','subtotal_W']))
