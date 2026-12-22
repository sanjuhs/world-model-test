"""Score the saved agreement predictions. Model inference is deliberately absent."""
from __future__ import annotations

import argparse
import json
from statistics import mean

import numpy as np

from . import agreement_eval as a

OUT=a.OUT


def margins(data):
    data=data.astype(np.float64)
    return data[...,0]-data[...,1]


def choice_stats(data):
    """Rows [noun, frame, subject number, field]. No partial credit for ties."""
    a.require(data.ndim==4 and data.shape[-2:]==(2,5),'Invalid rows')
    data=data.astype(np.float64)
    m=margins(data)
    s,p=m[...,0],m[...,1]
    correct=np.stack([s>0,p<0],axis=-1)
    pairs=correct.all(-1)
    delta=s-p
    per_suffix=delta.mean(axis=0)
    mass=np.exp(data[...,:2]-data[...,2:3]).sum(-1)
    ranks=np.stack([data[...,0,3],data[...,1,4]],axis=-1)
    a.require((ranks>=1).all() and (ranks<=4096).all() and
              (mass>0).all() and (mass<1.00001).all(), 'Invalid mass or rank')
    out=dict(n=int(pairs.size), hits=int(pairs.sum()), pair=float(pairs.mean()),
             choice=float(correct.mean()), singular=float(correct[...,0].mean()),
             plural=float(correct[...,1].mean()), ties=int((m==0).sum()),
             direction=float((delta>0).mean()), contrast=float(delta.mean()),
             per_noun_contrast=delta.mean(axis=1).tolist(), per_noun_pair=pairs.mean(axis=1).tolist(),
             per_suffix_pair=pairs.mean(axis=0).tolist(), per_suffix_contrast=per_suffix.tolist(),
             mass=float(mass.mean()), rank_one=float((ranks==1).mean()), median_rank=float(np.median(ranks)))
    if m.shape[1]!=1:
        a.require(m.shape[1]%2==0,'Unpaired distractors')
        agree=np.arange(m.shape[1])[:,None]%2==np.arange(2)[None,:]
        out.update(congruent=float(correct[:,agree].mean()), conflict=float(correct[:,~agree].mean()),
                   quartet=float((pairs[:,0::2] & pairs[:,1::2]).mean()),
                   passed=bool(pairs.mean()>=.5 and (per_suffix>0).all()))
    return out


def patch_stats(clean,patched):
    """Each patch contributes two directions, with sign fixed by the recipient."""
    m=margins(clean)
    s,p=m[...,0],m[...,1]
    a.require(patched.shape==(9,2,*m.shape,2),'Wrong patch layout')
    out=[]
    for i,(edited,other) in enumerate(margins(patched)):
        if i==0:
            np.testing.assert_allclose(edited,m[...,::-1],atol=4.e-4,rtol=0)
            np.testing.assert_allclose(other,np.roll(m,-1,axis=0),atol=4.e-4,rtol=0)
        if i==8:
            for z in (edited,other):
                np.testing.assert_allclose(z,m,atol=4.e-4,rtol=0)
        u,v=edited[...,0],edited[...,1]
        first,second=s-u,v-p
        effect=(first+second)*.5
        complement=((s-p)+(u-v))*.5
        np.testing.assert_allclose(complement+effect,s-p,atol=1.e-10,rtol=1.e-10)
        out.append(dict(boundary=i, subject=float(effect.mean()),
                        complement=float(complement.mean()), interaction=float((s+p-u-v).mean()),
                        singular_change=float(first.mean()), plural_change=float(second.mean()),
                        change_abs=float(np.abs(edited-m).mean()), control_abs=float(np.abs(other-m).mean())))
    return out


def summarize():
    index=a.verify()
    grid,nouns,suffixes,choices,counts=a.agreement.build()
    a.require(json.loads(json.dumps([nouns,suffixes,choices,counts]))==
              [index[k] for k in ('nouns','suffixes','choices','counts')],'Changed prompt set')
    result=dict(nouns=nouns,suffixes=suffixes,records=[],archive=index['raw_sha256'],
                index_sha256=a.digest(OUT/'index.json'),scorer_sha256=a.digest(a.p.ROOT/'agreement_report.py'))
    with np.load(OUT/'raw.npz',allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['prompts'],grid)
        for r in index['records']:
            key=r['key']
            clean=arrays[key+'_clean']
            bare=arrays[key+'_bare']
            a.require(clean.shape==(40,16,2,5) and bare.shape==(40,2,5),'Data coverage')
            row={**r,'full':choice_stats(clean),'bare':choice_stats(bare[:,None])}
            if r['trained']:
                row['patches']=patch_stats(clean,arrays[key+'_patch'])
            result['records'].append(row)
    trained=[r for r in result['records'] if r['trained'] and r['arm']=='B']
    a.require([r['seed'] for r in trained]==list(a.SEEDS),'Missing seed')
    result.update(passed=all(r['full']['passed'] for r in trained),
                  passing_seeds=sum(r['full']['passed'] for r in trained))
    return result


def groups(result,arm,trained=True):
    return [r for r in result['records'] if r['trained']==trained and r['arm']==arm]


def average(result,arm,key,task='full',trained=True):
    return mean(r[task][key] for r in groups(result,arm,trained))


def line(row):
    return '| '+' | '.join(map(str,row))+' |'


def show(result):
    passed=result['passing_seeds']
    word='met' if result['passed'] else 'missed'
    parts=['# Does the verb follow the subject?', '',
        f"**The fully nonnegative B language model {word} the target.** {passed}/3 runs got both verbs right on at least half of the 640 pairs and had a positive mean contrast for every suffix. A pair only counts if the model prefers “is” for one subject and “are” for several. It gets no credit for choosing a single verb twice.", '',
        '> The bird by the trees …', '>', '> The birds by the trees …', '',
        'The 1,280 prefixes cross 40 noun pairs with 16 suffixes. The words were familiar. None of the complete prefixes appeared as a normalized phrase in the training records. Changing the subject leaves the last three tokens unchanged. The final noun agrees with the subject in half the prompts and conflicts in the others. Each row averages three runs of an eight-layer language model. The separate word memory plays no role.', '',
        '## Can the model choose the right verb?', '',
        'Bare pairs end right after the subject. Full pairs end after the intervening phrase. Random is the same full test on untrained models. Match and conflict count individual choices with the final noun agreeing or disagreeing with the subject. The last column requires all four combinations of subject and location to be right.', '',
        line(['Model','Bare pairs','Full pairs','Random','Match','Conflict','All four']),
        line(['---']+['---:']*6)]
    for arm in a.ARMS:
        vals=[average(result,arm,'pair','bare'),average(result,arm,'pair'),
              average(result,arm,'pair',trained=False),
              *(average(result,arm,key) for key in ('congruent','conflict','quartet'))]
        parts.append(line([arm]+[f'{v:.2%}' for v in vals]))
    parts.extend(['','## Sensitivity and confidence','',
        'Margin is the logit of “is” minus that of “are”. Contrast is the change in this margin when the subject goes from plural to singular. Positive contrasts indicate a shift in the expected direction, even if the model never changes its preferred word. Mass is the combined probability of the two verbs. Rank one counts prompts where the intended verb has the highest logit in the whole vocabulary. Many other words could also follow the prefix.', '',
        line(['Model','Seed','Correct pairs','Individual','Positive contrast','Contrast (nats)','Worst suffix (nats)','Mass','Rank one']),
        line(['---']+['---:']*8)])
    for arm in a.ARMS:
        for r in groups(result,arm):
            z=r['full']
            parts.append(line([arm,r['seed'],f"{z['hits']}/{z['n']}",f"{z['choice']:.2%}",
                f"{z['direction']:.2%}",f"{z['contrast']:+.4f}",f"{min(z['per_suffix_contrast']):+.4f}",
                f"{z['mass']:.2%}",f"{z['rank_one']:.2%}"]))
    parts.extend(['','## Which hidden states still affect the verb?', '',
        'Exchange the hidden states at just the subject position between the two prompts. Then run the remaining layers. The entries below are half the reduction in the original contrast, averaged over all pairs and seeds, in nats. If the subject swap fully reverses the contrast, this equals the original contrast. Positive values indicate an effect in the expected direction. Later positions can already carry information about the subject, and contributions can cancel.', '',
        'Column zero means the embedding boundary, where the intervention amounts to changing the input. The last boundary comes after layer eight. At that point the model only reads the final position, so a subject swap has no effect. Both endpoints serve as implementation checks.', '',
        line(['Model',*range(9)]),line(['---']+['---:']*9)])
    def change(arm,i,field):
        return mean(r['patches'][i][field] for r in groups(result,arm))
    for arm in a.ARMS:
        parts.append(line([arm]+[f"{change(arm,i,'subject'):+.4f}" for i in range(9)]))
    parts.extend(['','### Checking the size of the edit','',
        'At the midpoint, compare changing number with replacing the subject by a different word of the same number. Both edits change one position. Their vector distances can differ. The first two columns give the average absolute change in verb margin. The other columns track signed effects. The subject and remaining positions add to the original contrast. The interaction measures how much the two directions of the subject edit differ.', '',
        line(['Model','Change number','Change noun','Subject','Other positions','Interaction']),
        line(['---']+['---:']*5)])
    for arm in a.ARMS:
        parts.append(line([arm]+[f"{change(arm,4,key):.4f}" for key in
             ('change_abs','control_abs','subject','complement','interaction')]))
    parts.extend(['','## Scope and checks','',
        'These are newly constructed English phrases with a fixed word order. A first-noun rule could solve all of them. Verbs may have low probability. A change to the margin alone cannot show general grammar or identify a concept neuron. Repeated nouns and frames make examples dependent. The random controls start at eight layers with default thresholds, so they give an initialization reference only.', '',
        'Each run checked frozen parameters, unchanged states before the noun, bare-prefix equivalence and replay without edits. Both endpoint identities passed. Array axes for the clean logits are noun, suffix, number, field. For intervention logits, prepend boundary and edit type. Bare logits omit the suffix. Field labels, cohort order, prompt IDs and source hashes accompany the raw arrays.', '',
        '[Plan](../../AGREEMENT.md) · [Data and counts](../../AGREEMENT_DATA.md) · [Generator](../../../curriculum/agreement.py) · [Inference](../../agreement_eval.py) · [Scoring](../../agreement_report.py) · [All results](summary.json) · [Index](index.json) · [Raw logits](raw.npz)',''])
    return '\n'.join(parts)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    summary=summarize()
    text=show(summary)
    if args.write:
        a.p.write_json(OUT/'summary.json',summary)
        (OUT/'README.md').write_text(text)
    a.require(json.loads((OUT/'summary.json').read_text())==json.loads(json.dumps(summary)) and
              (OUT/'README.md').read_text()==text,'Results do not match saved outputs')
    print('Verified raw results for',len(summary['records']),'models and controls')
