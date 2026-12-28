"""Streaming W4 system design space, batch one. No hardware measurement here."""
from pathlib import Path
import csv, math
import numpy as np

HERE=Path(__file__).resolve().parent
FRAME=64/65
TRIALS=128
TILE=2**20
SCALE=4.25/8
LAYERS={
    8:(32,4096,1024,((40_000_000,32),(30_000_000,32),(180_000_000,32))),
    14:(48,5120,1024,((5120*(5120+2*1024),48),(5120**2,48),
                     (5120*2*13824,48),(13824*5120,48),(152064*5120,1)))}


def rows(file):
    with (HERE/file).open() as f:
        return list(csv.DictReader(f))


def save(name,table):
    records=list(table)
    with (HERE/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        wr.writeheader()
        for r in records:
            wr.writerow({k:format(v,'.11g') if isinstance(v,float) else v for k,v in r.items()})
    return records


def choices():
    # Clock and voltage are design points. No claim that a wide pad ring exists.
    for lanes in (512,1024,1536,2048,2560,3072,4096,5120,6144):
        for rate in (1,2,2.5,3):
            yield lanes,rate


def constraints():
    for model in (8,14):
        for t in (100,150):
            for rate in (1,2,2.5,3):
                gbps=model*4.25*t
                yield dict(model_B=model,tokens_s=t,weights_GBs=gbps/8,
                           lane_Gbps=rate,framing=FRAME,minimum_data_wires=math.ceil(gbps/(rate*FRAME)),
                           groups32_no_stalls=math.ceil(gbps/(rate*FRAME*32)),
                           wires_at_85pct_delivery_in_32s=32*math.ceil(gbps/(rate*FRAME*32*.85)),
                           budget_all_fJ_per_weight_bit=1e6/gbps,
                           ceiling_512_tps=512*rate*FRAME/(model*4.25))


def sweep(model,proposals):
    """Time in us. Two buffers each at source and receiver. One weight read per group of positions."""
    L,d,h,groups=LAYERS[model]
    npos=1+proposals
    active=sum(n*k for n,k in groups)
    params=active/1e9
    GB=params*SCALE
    # 512 internal banks x 32 B x 200 MHz at 65% sustained. KV lives in the player.
    bank=512*32*.2*.65
    kv_bw=1536
    settings=list(choices())
    link=np.asarray([lanes*rate*FRAME/8 for lanes,rate in settings])[None,None,:]
    peak=6144 if proposals else (3072 if model==8 else 5120)
    effective=.70*peak
    rng=np.random.default_rng(5514)
    dense=np.zeros((TRIALS,len(settings)))
    for size,repeats in groups:
        rom=wire=alu=old_wire=old_alu=0.
        for offset in range(0,size,TILE):
            n=min(TILE,size-offset)
            kb=n*SCALE/1000
            rom=np.maximum(rom,old_wire)+kb/bank
            interruptions=(rng.random((TRIALS,repeats,1))<.02)*1.
            old_wire,wire=wire,np.maximum(np.maximum(rom,wire),old_alu)+kb/link+interruptions
            old_alu,alu=alu,np.maximum(wire,alu)+n*npos/(1000*effective)
        dense+=(alu+2.).sum(axis=1)
    for context in (2048,8192):
        kv=4*L*h*(context+npos)/1e9
        attn=2*d*L*(context*npos+npos*(npos-1)/2)/1e9
        target_ms=dense/1000+1000*max(kv/kv_bw,attn/effective)
        for p in ((.5,.7,.85,.95) if proposals else (0.,)):
            useful=sum(p**i for i in range(npos))
            draft_ms=.5*proposals
            wall_ms=target_ms+draft_ms
            for k,(lanes,rate) in enumerate(settings):
                mean=wall_ms[:,k].mean()
                throughput=1000*useful/mean
                ceiling=useful*link[0,0,k]/GB
                assert throughput<ceiling
                assert throughput*params*npos/useful<effective
                yield dict(model_B=model,context=context,weights_GB=GB,lanes=lanes,
                    clock_pairs=lanes//32,lane_Gbps=rate,link_GBs=link[0,0,k],
                    peak_GMACs=peak,bank_GBs=bank,KV_GBs=kv_bw,KV_GB_pass=kv,
                    attention_GMAC_pass=attn,proposals=proposals,conditional_acceptance=p,
                    draft_ms_per_round=draft_ms,expected_tokens_round=useful,
                    target_dense_GMAC_token=params*npos/useful,
                    raw_link_ceiling_tps=ceiling,mean_round_ms=mean,
                    p95_round_ms=np.percentile(wall_ms[:,k],95),mean_tps=throughput,
                    target_weight_GBs=GB*throughput/useful)


def speed():
    for b in (8,14):
        for k in (0,2,4):
            yield from sweep(b,k)


def work_energy():
    # Full utilization gross MAC and one SRAM read/write pair. Even this
    # excludes idle bubbles, routing, clock distribution, and SRAM leakage.
    macs=rows('../reader-optimization/compute/results/power.csv')
    sram=float(rows('../reader-optimization/buffer/estimates.csv')[0]['pair_pJ_bit'])
    for x in macs:
        if x['corner']!='tt' or x['traffic']=='idle':
            continue
        for model in (8,14):
            for t in (10,100,150):
                for k,p in ((0,0),(2,.7),(4,.7),(4,.85),(4,.95)):
                    useful=sum(p**i for i in range(k+1))
                    mac=model*t*(k+1)/useful*float(x['pJ_MAC'])/1000
                    bits=model*4.25*t/useful
                    buf=bits*sram/1000
                    yield dict(model_B=model,tokens_s=t,traffic=x['traffic'],proposals=k,
                        conditional_acceptance=p,expected_tokens_round=useful,
                        main_weight_Gbps=bits,MAC_W=mac,buffer_dynamic_W=buf,
                        MAC_plus_buffer_W=mac+buf,remaining_rail_W_for_1W_at_90pct=.9-mac-buf,
                        MAC_only_all_input_fJ_per_weight_bit=(1-mac)*1e6/bits)


if __name__=='__main__':
    save('requirements.csv',constraints())
    results=save('speed.csv',speed())
    assert len(results)==1296
    assert all(r['mean_round_ms']<=r['p95_round_ms'] for r in results)
    save('partial_energy.csv',work_energy())
    for r in results:
        if r['context']==2048 and r['lane_Gbps']==2 and r['conditional_acceptance'] in (0.,.7,.85):
            print(*(round(r[k],2) for k in ('model_B','lanes','proposals','conditional_acceptance','mean_tps')))
