"""Direct shape accounting, comparison with archived network, and tagged port replay."""
from collections import defaultdict
import csv
from schedule import (src,ceil,PERIODS,calendar,arrange,assign,Packet,place,verify,shapes,peak)
from sinks import dispatch

def read(path):
    with (src/(path+'.csv')).open() as f:return list(csv.DictReader(f))

def pick(rows,**kw):
    row,=[r for r in rows if all(r[k]==str(x) for k,x in kw.items())]
    return row

passes=read('passes')
projs=read('projections')
old=read('../reduction/passes')
banks=read('../reduction/banks/summary')
slots=read('slots')
assert len(passes)==120 and len(projs)==600 and len(slots)==36
fields='model_B groups layout direction period guard'.split()
for r in passes:
    key={k:r[k] for k in fields}
    P=int(r['period']);g=int(r['groups']);m=int(r['model_B'])
    parts=[p for p in projs if all(p[k]==x for k,x in key.items())]
    assert len(parts)==5
    for p in parts:
        R=int(p['rows']);C=int(p['cols']);q=C//512
        bursts=q*ceil(R/24)
        T=ceil(bursts/g)
        assert int(p['trios'])==T and int(p['bursts'])==bursts
        assert int(p['padded_weights'])==g*T*12288 and int(p['logical_weights'])==R*C
        assert int(p['dummy_chunks'])==g*T-bursts
        assert int(p['source_scalars'])==24*ceil(R/8)
        assert int(p['merged_scalars'])==(q-1)*int(p['source_scalars'])
        assert int(p['activation_reads'])==96*g*T
        assert int(p['fill_cycles'])==96*q
        assert 96*g<=int(p['fill_writes'])<=192*g
        assert int(p['max_slots'])<=2
        assert int(p['reads'])==int(p['writes'])==int(p['spill_scalars'])+int(p['buffered_scalars'])
        assert int(p['node_peak_ports'])<=int(p['node_max'])
        assert int(p['node_sum'])<=int(r['macros'])
        assert int(p['pack_wait'])+72+int(p['guard'])<=P
        assert int(p['max_dwell'])<=min(P-82,114)
        assert int(p['useful_tail_cycles'])<=int(p['tail_cycles'])<=int(p['single_sink_tail_cycles'])
        if g==56 and r['guard']=='32':
            # G/Q independent chains, each simultaneous within a trio.
            assert g%q==0 and int(p['max_slots'])==1
            assert int(p['pack_wait'])==q-1 and not int(p['reads'])
            assert int(p['sink_ports'])==g//q
            assert int(p['tail_cycles'])==196+q-1+72-P
    for k in ('trios','cycles_budget','fill_cycles','tail_cycles','activation_reads','fill_writes',
              'padded_weights','logical_weights','reads','writes','merged_scalars','source_scalars'):
        assert sum(int(x[k])*int(x['repeats']) for x in parts)==int(r[k])
    assert m*10**9==int(r['logical_weights'])
    assert int(r['total_cycles'])==P*int(r['trios'])+int(r['tail_cycles'])+int(r['fill_cycles'])
    assert abs(int(r['total_cycles'])*6e-6-float(r['dense_ms']))<1e-7
    if P in (138,196) and r['guard']=='40':
        q={k:r[k] for k in ('model_B','groups','layout','direction','period','banked','latency','offset')}
        earlier=pick(old,**q)
        assert r['useful_tail_cycles']==earlier['tail_cycles']
        for k in 'trios fill_writes source_scalars merged_scalars buffered_scalars spill_scalars'.split():
            assert r[k]==earlier[k]
        if P==196:
            ref=pick(banks,**q)
            assert all(ref[k]==r[k] for k in ['macros','max_node_macros','reads','writes','unrotated_macros'])
for r in slots:
    assert int(r['first_capture_slot'])+11+int(r['base_wait'])==196
    assert int(r['chain_slot'])==223 and int(r['setup_spare_cycles'])>=7
    assert int(r['chain_wait'])<=int(r['max_wait'])<=int(r['period'])-82
    assert int(r['max_skew'])<=2
assert dispatch((72,)*7)[:3]==(126,220,32)
for s in read('sinks'):
    r=pick(passes,groups=56,period=s['period'],layout='ordered',guard=32)
    assert s['fifo_reads']==s['fifo_writes']==r['source_scalars']
    assert int(s['total_cycles'])-int(r['total_cycles'])==int(s['tail_cycles'])-int(r['tail_cycles'])
    assert int(s['max_depth'])==32 and int(s['peak_words'])==220
    assert int(s['tail_cycles'])<int(r['single_sink_tail_cycles'])
# Force one bad port allocation and prove the verifier rejects it.
a=Packet(0,'incoming',0,90,72)
b=Packet(1,'local',70,175,72)
assert place([a,b])[0]==2
try:verify([(0,0,a),(0,1,b)],1)
except AssertionError:pass
else:raise AssertionError('overlapping SRAM writes accepted')

# Reconstruct the requests from independent capture timing rather than
# reusing the scheduler's branch flags. Exercise each 128-bit port one
# memory edge at a time with distinct row/offset and source identities.
checked=0
for trial in read('chain'):
    assert trial['result']=='PASS'
    R,C,P,G,guard=(int(trial[k]) for k in ('rows','cols','period','groups','guard'))
    plan=arrange('ordered',R,C,G)
    paths=assign(R,C,G,plan,1)
    jobs=defaultdict(list)
    for k,r,i,c,local,up,begin,stop in calendar(paths,G,R,len(plan[0]),P,guard):
        prep=40 if guard==40 else max(int(x['base_wait']) for x in slots)+10
        if begin+72>local+P-prep:
            jobs[k].append(Packet(r,'local',local,begin-2,stop-begin))
        if i and up!=begin:
            jobs[k].append(Packet(r,'incoming',up,begin-2,stop-begin))
    count=0
    for seq in jobs.values():
        _,assigned=place(seq)
        grouped=defaultdict(list)
        for bank,slot,p in assigned:
            for t,read in ((p.write,False),(p.read,True)):
                grouped[bank].append((t,read,slot,p))
        for ops in grouped.values():
            mem=[None]*256
            prior=-1
            for t,read,slot,p in sorted(ops):
                for i in range(p.width):
                    assert t+i>prior
                    prior=t+i
                    address=slot*72+i
                    token=(p.row%4096,p.source,p.row,i)
                    if read:
                        assert mem[address]==token
                        mem[address]=None
                        count+=1
                    else:
                        assert mem[address] is None
                        mem[address]=token
            assert not any(mem)
    assert count==int(trial['incoming_reads'])+int(trial['local_spill_words'])
    checked+=count
print('PASS 120 full passes, 600 projections, 20 baseline matches, 6 registered ring tests,',
      checked,'tagged SRAM writes and reads, and an injected port collision')
