"""Batch-one weight placement study. All rates are decimal. No node scaling law."""
import csv
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SCALE = (4 + 16 / 64) / 8
D, H, V, L, F = 5120, 1024, 152064, 48, 13824
GROUPS = (D*(D+2*H), D*D, D*2*F, F*D)
OUTPUT = V*D
ACTIVE = L*sum(GROUPS) + OUTPUT
STORED = ACTIVE+OUTPUT
SEED = 5814
TRIALS = 128
TILE = 2**20
BASE_GB = 14*SCALE


def write(name, records):
    rows = list(records)
    with (HERE/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:format(v,'.11g') if isinstance(v,float) else v for k,v in row.items()})


def demand():
    for params in (8,14):
        for t in (100,125,150):
            b = params*SCALE*t
            yield dict(parameters_B=params, tokens_s=t, weights_GB=params*SCALE,
                       weights_GBs=b, Gbit_s=b*8, dense_TMACs=params*t/1000,
                       raw_Gbps_per_512_at_80pct=b*8/512/.8, mJ_per_token_at_1W=1000/t,
                       all_1W_to_weights_fJ_bit=1e6/(b*8),
                       weight_W_at_4p5_pJ_bit=4.5*b*8/1000,
                       weight_W_at_0p1_pJ_bit=.1*b*8/1000)


def schedule(positions=1):
    # Each profile selects an effective ROM/DRAM rate and optional connector,
    # peak MAC rate, effective KV bandwidth and interruption model. None implies a node.
    specs=[]
    for bw,peak in ((768,3072),(960,3072),(1152,4096),(1280,4096),(1440,4096),
                    (1536,4096),(1536,5120),(1792,5120)):
        specs.append(("local",bw,0,peak,bw,.02,1.))
    specs.append(("local",768,0,6144,768,.02,1.))
    specs.append(("local",960,0,6144,960,.02,1.))
    specs.append(("local_slow_service",1536,0,5120,1536,.10,4.))
    for mhz in (100,150):
        for wire in (51.2, 1024, 1280, 1536):
            specs.append(("removable",512*32*mhz*.001*.65,wire,5120,1024,.02,1.))
    specs.append(("removable",512*32*200*.001*.65,1792,5120,1536,.02,1.))
    a, link, peak, kv, prob, jitter = [np.array(x)[None,None,:] for x in zip(
        *[s[1:] for s in specs])]
    local = link==0
    mac = peak*.70
    rng=np.random.default_rng(SEED)
    total = np.zeros((TRIALS,len(specs)))
    for weights, count in [(w,L) for w in GROUPS]+[(OUTPUT,1)]:
        # Times in us. A buffer in each pair remains allocated until its
        # downstream stage completes. Drain the pipeline at each barrier.
        bank = tx = alu = tx_old = alu_old = 0.
        for offset in range(0,weights,TILE):
            n = min(TILE,weights-offset)
            kb = n*SCALE/1000
            delay = (rng.random((TRIALS,count,1))<prob)*jitter
            bank = np.maximum(bank,np.where(local,alu_old,tx_old)) + kb/a + np.where(local,delay,0.)
            tx_old,tx = tx,np.where(local,bank,
                np.maximum(np.maximum(tx,bank),alu_old)+kb/np.where(local,1,link)+delay)
            alu_old,alu = alu,np.maximum(alu,tx)+n*positions/(1000*mac)
        total += (alu+2.).sum(axis=1)
    for depth in (2048,8192):
        kv_gb=4*L*H*(depth+positions)/1e9
        attention_gmac=2*D*L*(depth*positions+positions*(positions-1)/2)/1e9
        times = total/1000 + 1000*np.maximum(kv_gb/kv,attention_gmac/mac)[0]
        for j,(arch,bw,wire,rate,kvbw,pause,delay) in enumerate(specs):
            latency = times[:,j]
            floor = 1000*max(ACTIVE*SCALE/1e9/bw, ACTIVE*positions/1e9/(rate*.70),
                             ACTIVE*SCALE/1e9/wire if wire else 0)
            assert min(latency)>floor
            yield dict(architecture=arch,context=depth,weight_GB=ACTIVE*SCALE/1e9,
                       KV_GB=kv_gb,attn_GMAC=attention_gmac,memory_GBs=bw,
                       connector_GBs=wire or "",peak_GMACs=rate,KV_GBs=kvbw,
                       interruption_prob=pause,interruption_us=delay,
                       mean_ms=latency.mean(),tokens_s=1000/latency.mean(),
                       p95_latency_ms=np.percentile(latency,95),slow_side_tokens_s=1000/np.percentile(latency,95))


def reuse():
    for r in schedule(positions=3):
        if r["architecture"]!="local" or r["peak_GMACs"]!=6144:
            continue
        for p in (.5,.7,.85):
            useful=1+p+p*p
            for draft_ms in (.5,1.5):
                latency=r["mean_ms"]+2*draft_ms
                yield dict(context=r["context"],memory_GBs=r["memory_GBs"],peak_GMACs=6144,
                           proposals=2,conditional_acceptance=p,draft_ms_each=draft_ms,
                           mean_tokens_per_pass=useful,round_ms=latency,
                           mean_tokens_s=1000*useful/latency,
                           main_weights_GBs_at_150=r["weight_GB"]*150/useful,
                           main_compute_multiplier=3/useful)


def geometry():
    for label,density in (("28nm_TOM",1.308),("density_scenario_only",2.0),
                          ("density_scenario_only",3.0),("7nm_TOM",4.30)):
        for desc,gb in (("14B",BASE_GB),("Qwen_like_matrices",STORED*SCALE/1e9)):
            area=gb*1000/density
            yield dict(case=label,density_MB_mm2=density,model=desc,GB=gb,
                       macro_mm2=area,percent_disc=100*area/(math.pi*60**2),
                       min_dies_100mm2_80pct_macros=math.ceil(area/80))


def energy():
    # Only for a W4 direct streaming design. This is an inverse energy budget,
    # not an assignment of per-bit energies to fabricated process nodes.
    for t in (100,150):
        bits=8*BASE_GB*t
        kvbits=8*4*L*H*2049*t/1e9
        gmac=(14+2*D*L*2048/1e9)*t
        for full_path in (.02,.04,.05,.1,.3,1.2,4.5):
            for mac in (.1,.25,.55):
                power=full_path*bits/1000
                arithmetic=mac*gmac/1000
                kv=.3*kvbits/1000
                fixed=.10
                yield dict(tokens_s=t,weight_path_pJ_bit=full_path,compute_pJ_MAC=mac,
                           KV_pJ_bit=.3,weight_W=power,arithmetic_W=arithmetic,KV_W=kv,
                           other_W=fixed,efficiency=.9,input_W=(power+arithmetic+kv+fixed)/.9,
                           break_even_weight_path_fJ_bit=(.9-arithmetic-kv-fixed)*1e6/bits)


def load_cases():
    for name,rate,power in (("microSD_rate_example",.080,None),("UFS4",4.2,None),
                            ("990_PRO_1TB",7.45,5.4)):
        seconds=BASE_GB/rate
        yield dict(flash=name,ideal_GBs=rate,load_s=seconds,read_W=power,
                   drive_J_if_simultaneous=power*seconds if power else None,
                   max_direct_tokens_s=rate/BASE_GB)


def check(rows):
    assert ACTIVE==13990625280 and STORED==14769192960
    assert BASE_GB==7.4375
    assert math.isclose(BASE_GB*150,1115.625)
    assert len(rows)==40
    assert all(r["tokens_s"]<6.90 for r in rows if r["connector_GBs"]==51.2)
    assert all(r["slow_side_tokens_s"]<=r["tokens_s"] for r in rows)
    assert all(math.isclose(r["tokens_s"]*r["mean_ms"],1000) for r in rows)
    assert all(r["tokens_s"]*r["weight_GB"]<=r["memory_GBs"] for r in rows)
    assert all(r["tokens_s"]*r["weight_GB"]<=r["connector_GBs"] for r in rows if r["connector_GBs"])
    assert abs(list(geometry())[0]["macro_mm2"]-5686.162)<.001
    assert all(math.isclose(.9*r['input_W'],r['weight_W']+r['arithmetic_W']+r['KV_W']+r['other_W'])
               for r in energy())


if __name__=="__main__":
    rows=list(schedule())
    check(rows)
    for name,table in [("requirements",demand()),("schedule",rows),("area",geometry()),
                       ("energy",energy()),("reuse",reuse()),("loading",load_cases())]:
        write(name+".csv",table)
    print("OK",ACTIVE,STORED, "matrix storage GB",STORED*SCALE/1e9)
