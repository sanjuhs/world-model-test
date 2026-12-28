"""Can the 10-token/s budget be scheduled with the earlier 128 dot-product blocks?"""
from dataclasses import replace
import sys
import numpy as np
from architectures import HERE,save

sys.path.insert(0,str(HERE.parent/'experiments'))
import decode


def target():
    for depth in (2048,8192):
        s=replace(decode.Setup(),context=depth)
        for mode,active,slots in [('byte_headers',8,10),('fixed_duty',425,640),
                                  ('burst',64,65),('prearranged',1,1)]:
            # One 512 B word every 8 ns while sending. Timing rounded at each
            # tile. A source FIFO streams on demand with an assumed 10 ns startup.
            # The double buffer in the player cannot refill an occupied tile.
            rng=np.random.default_rng(55128)
            elapsed=np.zeros((128,32))
            transmitted=0
            for count in (40_000_000,30_000_000,180_000_000):
                wire=done=previous=0.
                for offset in range(0,count,s.tile_params):
                    n=min(s.tile_params,count-offset)
                    words=int(np.ceil(n*s.bytes_per_param/512))
                    if mode=='burst':
                        ns=8*(words+int(np.ceil(words/64)))
                    elif mode=='byte_headers':
                        ns=10*words
                    elif mode=='fixed_duty':
                        # Uniform service equivalent for a strict duty cap.
                        ns=8*words*slots/active
                    else:
                        ns=8*words
                    transmitted+=32*ns
                    jitter=(rng.random(elapsed.shape)<s.stall_prob)*s.stall_us
                    wire=np.maximum(wire,previous)+.010+ns*.001+jitter
                    previous,done=done,np.maximum(wire,done)+n/(s.core*1000)
                elapsed+=done+s.barrier_us
            w=decode.workload(s)
            kv_ms=1000*max(w['kv_GB']/s.kv_GBs,w['attention_GMAC']/s.core)
            ms=elapsed.sum(axis=1)/1000+kv_ms
            yield dict(context=depth,mode=mode,nominal_efficiency=active/slots,
                payload_GB=w['weights_GB'],scheduled_wire_ms=transmitted/1e6,
                KV_attention_ms=kv_ms,peak_GMACs=s.core_GMACs,KV_GBs=s.kv_GBs,
                mean_ms=ms.mean(),p95_ms=np.percentile(ms,95),
                mean_tps=1000/ms.mean(),p95_rate=1000/np.percentile(ms,95))


if __name__=='__main__':
    save('target.csv',target())
