"""Pinned published benchmark summaries. Retain counts, never model weights."""
from pathlib import Path
import csv,io,sys
from fractions import Fraction

HERE=Path(__file__).resolve().parent
BASE='https://awsdocs-neuron.readthedocs-hosted.com/en/{}/vllm-neuron/docs/tutorials/tutorial-{}.html'
EAGLE=BASE.format('v2.34.0','eagle3-speculative-decoding-llama-3-1')
DFLASH='dflash-speculative-decoding'
PEAGLE='https://github.com/vllm-project/speculators/blob/af27a7418dab40dff1d8fbac5c932ba34aed4e2e/docs/user_guide/tutorials/train.md#p-eagle'
# Positional rates in hundredths of a percentage point.
BENCHMARKS=[
    ('eagle_sharegpt','Llama-3.1-8B-Instruct','EAGLE3','ShareGPT',100,8884,26652,14585,2.64,54.72,
     (7276,5325,3816),EAGLE),
    ('dflash_sharegpt','Llama-3.1-8B-Instruct','DFlash','ShareGPT',100,6075,54675,17480,3.88,31.97,
     (7967,5906,4380,3233,2390,1816,1355,1002,724),BASE.format('v2.34.0',DFLASH)),
    ('dflash_sonnet','Llama-3.1-8B-Instruct','DFlash','Sonnet',50,903,8127,5801,7.42,71.38,
     (9723,9657,9037,8339,8140,6368,5581,4585,2813),BASE.format('v2.33.1',DFLASH)),
    ('peagle_sanity','Qwen3-8B','P-EAGLE','SpecBench',80,None,None,None,1.53,13.35,
     (4084,1084,158,15),PEAGLE)]
def unique_count(n,bp):
    # At these N, each decimal percentage band admits exactly one integer count.
    x,=[i for i in range(n+1) if 2*abs(10000*i-bp*n)<n]
    return x

def rows():
    rates=[dict(case='assumption85',p_first=.85,p_both=.7225,p_second_given_first=.85,expected_tokens=2.5725)]
    sources=[]
    for case,target,method,dataset,prompts,n,k,t,al,ar,display,url in BENCHMARKS:
        if n:
            prefix=[unique_count(n,x) for x in display]
            assert sum(prefix)==t and n*len(display)==k
            p=[Fraction(x,n) for x in prefix]
        else:
            prefix=[]
            p=[Fraction(x,10000) for x in display]
        assert all(1>=a>=b>=0 for a,b in zip(p,p[1:]))
        assert round(float(1+sum(p)),2)==al
        assert round(float(100*sum(p)/len(p)),2)==ar
        first,two=p[:2]
        rates.append(dict(case=case,p_first=float(first),p_both=float(two),
            p_second_given_first=float(two/first),expected_tokens=float(1+first+two)))
        sources.append(dict(case=case,target=target,method=method,dataset=dataset,prompts=prompts,
            proposals=len(display),drafts=n,draft_tokens=k,accepted_tokens=t,
            reported_acceptance_pct=ar,reported_length=al,computed_length=float(1+sum(p)),
            position_percent=' '.join(f'{x/100:.2f}' for x in display),
            inferred_prefix_counts=' '.join(map(str,prefix)),url=url))
    return rates,sources

def archive(name,rows):
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,'.13g') if isinstance(v,float) else v for k,v in row.items()})
    path=HERE/(name+'.csv')
    if '--save' in sys.argv:path.write_text(buf.getvalue())
    else:assert path.read_text()==buf.getvalue(),name
    print(name,len(rows))
if __name__=='__main__':
    rates,sources=rows()
    archive('rates',rates)
    archive('sources',sources)
