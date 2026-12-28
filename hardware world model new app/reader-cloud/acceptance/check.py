"""Independent accounting identities and negative cases."""
import csv
from math import isclose
from evidence import HERE
from prefixes import exact

def read(name):
    with (HERE/(name+'.csv')).open() as f:return list(csv.DictReader(f))

def select(a,**keys):
    r,=[x for x in a if all(x[k]==str(v) for k,v in keys.items())]
    return r

rates=read('rates')
actual=read('results')
inputs=read('sources')
samples=read('samples')
baseline=read('../arithmetic/ledger')
assert len(rates)==len(samples)==5 and len(actual)==75
assert abs(exact((0.,0.))[0]-512)<1e-9
assert abs(exact((1.,1.))[0]-171)<1e-9
assert abs(exact((1.,1.))[1]-170)<1e-9
for a in rates:
    key=a['case']
    p,q,b,e=map(float,[a['p_first'],a['p_second_given_first'],a['p_both'],a['expected_tokens']])
    assert isclose(p*q,b) and isclose(e,1+p+b)
    if key!='assumption85':
        s=select(inputs,case=key)
        pos=list(map(float,s['position_percent'].split()))
        assert abs(1+sum(pos)/100-float(s['reported_length']))<=.005
        assert abs(1+p+q-e)>.01  # treating conditional probability as cumulative is wrong
    sim=select(samples,case=key)
    n,f,t,due,over=(int(sim[k]) for k in ('visits','first','both','due','overshoot'))
    assert n+f+t-over==4096*512 and 0<=t-due<=4096
    assert abs(n/4096-float(sim['exact_passes']))<.4
    for g in (48,56,64,72,84):
        for mode in ('goal','random','quantized'):
            x=select(actual,case=key,groups=g,mode=mode)
            assert abs(float(x['mJ_token'])*float(x['tps'])/1000-float(x['input_W']))<1e-8
            assert abs(float(x['passes'])-n/4096)<1e-8
            assert 0<=int(x['both150'])<=int(x['both100'])<=int(x['deadline100'])<=4096
            if key=='assumption85':
                y=select(baseline,groups=g,model_B=8,mode=mode,clocks='on')
                for k in ('passes','tokens_per_pass','tps','p05_tps','input_W','mJ_token','both100','both150','deadline150'):
                    assert isclose(float(x[k]),float(y[k]),rel_tol=1e-9),k
assert not any(int(x['both150']) for x in actual)
meta=read('metadata')
assert [int(x['bf16_elements']) for x in meta]==[950026240,1048626432]
print('PASS prefix accounting, exact moments, 15 control rows, 75 rate substitutions')
