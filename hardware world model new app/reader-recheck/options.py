"""What to change to keep a smaller contact array. Arithmetic bounds, no speed or quality claims."""
from architectures import save,FRAME

def options():
    for model in (8,14):
        for tps in (100,150):
            for lanes in (512,1024,1536,2048):
                for delivery in (1,.85):
                    for bits in (4,2):
                        scale=bits+.25
                        budget=lanes*2*FRAME*delivery/tps
                        full=model*scale
                        local=max(0,full-budget)
                        yield dict(stored_B=model,tokens_s=tps,lanes=lanes,lane_Gbps=2,
                            delivered_fraction=delivery,precision=bits,bits_per_param=scale,
                            maximum_crossing_Gbit_token=budget,
                            max_streamed_B_per_token=min(model,budget/scale),
                            minimum_fraction_local=local/full,
                            minimum_local_GB=local/8,minimum_local_GBs=local/8*tps,
                            local_W_at_4p5pJ=local*tps*4.5/1000,
                            max_all_active_assuming_no_local_B=budget/scale)


if __name__=='__main__':
    save('options.csv',options())
