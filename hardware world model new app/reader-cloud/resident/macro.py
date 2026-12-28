"""Screen known SRAM sizes for storing one complete, unmodified frame image per player."""
from resident import B,D
from math import ceil

def screen():
    for m,g,p in ((8,48,163),(8,56,138),(8,64,138),(14,96,196)):
        key=dict(model_B=m,groups=g,period=p)
        shape=B.pick(B.ROM/'capacity.csv',packing='dense',**key)
        bits=int(shape['read_B'])*8
        assert bits%(128*g)==0
        budget=B.pick(D/'budget.csv',mode='random',**key)
        rate=float(budget['mean_GBs'])
        library=B.rows(B.RAM/'views.csv')
        for spec in library:
            depth,width=map(int,spec['macro'].split('x'))
            # Each group draws a 128-bit word every 2 ns at peak. Replicate
            # banks if cycle >2 ns and split contiguous rows evenly across them.
            across=128//width
            worst=max(float(v['read_period_ns']) for v in library if v['macro']==spec['macro'])
            interleave=ceil(worst/2)
            assert float(spec['read_period_ns'])<=2*interleave
            banks=g*across*interleave
            count=banks*((bits+banks*width*depth-1)//(banks*width*depth))
            standby=count*float(spec['standby_uW'])*1e-6
            read=float(spec['read_pJ'])/width
            average=rate*8e-3*read
            kept=float(budget['free_store_input_W'])
            yield dict(**key,corner=spec['corner'],macro=spec['macro'],issue_banks=banks,
                 copies=count,read_B=bits//8,capacity_B=count*width*depth//8,
                 area_mm2=count*float(spec['macro_um2'])*1e-6,standby_W=standby,
                 initial_write_mJ=bits*float(spec['write_pJ'])/width*1e-9,
                 read_pJ_bit=read,average_read_W=average,
                 peak_read_W=g*64e-3*read,kept_input_W=kept,
                 input_read_only_W=kept+average/B.ETA,
                 input_with_standby_W=kept+(average+standby)/B.ETA)

if __name__=='__main__': B.save(D/'macro.csv',list(screen()))
