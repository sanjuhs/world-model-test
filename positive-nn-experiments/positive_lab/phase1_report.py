"""Combine verified Phase 1 cohorts without letting one task substitute for another."""
from pathlib import Path
import json
import math
from statistics import mean

import torch

from . import phase1_train as train, phase1_score as score, phase1_compare as compare
from . import phase1_binding_report as binding, phase1_strict_score as strict

ROOT=train.ROOT
NAMES=compare.NAMES
BIND_NAMES={'nonneg_asym':'Independent Q and K','qk_init':'Equal start, then separate',
            'qk_only':'Always tied','semi_nonnegative':'Semi, answer only','semi_prompt':'Semi, plus prompt loss'}
STRICT_NAMES={'nonneg_asym':'Asymmetric','nonneg_qk':'Tied Q/K'}
METRICS=('raw_ce','adjusted_ce','raw_mass_pp','adjusted_mass_pp','adjusted_ce_specificity',
         'adjusted_mass_pp_specificity','selectivity','effective')


def read(name):
    return json.loads((ROOT/name).read_text())


def collect():
    lm=compare.assemble()
    if read('language.json')!=lm:
        raise ValueError('Rebuild language comparison')
    reference=read('reference.json')
    if (reference['sources']!=score.signature() or
            {(r['kind'],r['seed']) for r in reference['rows']}!={(k,s) for k in score.prior.A for s in train.SEEDS}):
        raise ValueError('Stale references')
    for r in reference['rows']:
        cell=r['kind'],r['seed'],'log1p_init',0.
        if r['prior_sha256']!=train.digest(score.prior.path(cell)) or r['swaps']['pairs']!=366:
            raise ValueError('Mismatched baseline')
    a=read('features/results.json')
    features=a['results']
    if (len(features)!=9 or {(r['kind'],r['seed'],r['checkpoint_sha256']) for r in features}!=
            {(r['kind'],r['seed'],r['sha256']) for r in lm['rows']}):
        raise ValueError('Feature sample is incomplete')
    for r in features:
        if read('features/'+r['detail'])['summary']!=r or [l['depth'] for l in r['layers']]!=list(range(2,9)):
            raise ValueError('Mismatched intervention records')
    dose=read('features/dose.json')['records']
    if len(dose)!=9 or {(r['kind'],r['seed'],r['checkpoint']) for r in dose}!={
            (r['kind'],r['seed'],r['checkpoint_sha256']) for r in features}:
        raise ValueError('Incomplete equal-length comparison')
    for r in dose:
        stem=f"{r['kind']}_{r['seed']}.json"
        if (read('features/dose_'+stem)!=r or r['primary']!=train.digest(ROOT/'features'/stem)
                or r['code']!=train.digest(Path(__file__).with_name('phase1_features_dose.py'))):
            raise ValueError('Mismatched equal-length comparison')
    fa={}
    for k in train.KINDS:
        group=[r for r in features if r['kind']==k]
        item={key:{m:mean(r[key][m] for r in group) for m in METRICS} for key in ('v2_l2_7','v2_l8')}
        item['v1_l8']=mean(r['v1_l8']['adjusted'] for r in group)
        item['equal_length']={m:mean(r[m] for r in dose if r['kind']==k)
                              for m in ('ce','mass_pp','fraction_retained')}
        item['layers']=[dict(depth=i+2,**{m:mean(r['layers'][i][m] for r in group) for m in METRICS})
                        for i in range(7)]
        fa[k]=item
    b=read('binding/results.json')
    if not b['complete'] or b!=binding.assemble():
        raise ValueError('Binding replay changed')
    br=[]
    for r in b['results']:
        f=r['final']
        br.append(dict(kind=r['kind'],name=BIND_NAMES[r['kind']],half=r['half']['scenes'],
                       scenes=f['scenes'],middle=f['middle']['count'],correct=f['correct'],
                       changed=f['actor_intervention']['changed_answer']['count'],
                       both=f['actor_intervention']['correct_before_and_after']['count'],
                       four=f['scores']['4_brief']['scenes'],passed=r['binding_pass']))
    st=read('strict/results.json')
    if st['inputs']!=strict.inputs() or st['comparison']!=strict.compare(st[strict.BASE],st[strict.TIED]):
        raise ValueError('Stale strict scores')
    sr=[]
    for k,label in STRICT_NAMES.items():
        r=st[k]
        h=r['health']
        sr.append(dict(kind=k,name=label,parameters=r['parameters'],ppl=h['ppl'],prose=h['prose_ppl'],
                       rank=h['state_rank'],energy=h['state_top_energy'],delta_ce=h['delta_ce'],
                       v2_prose=r['v2']['language']['prose']['ppl'],v2_pairs=r['v2']['pairs']['hits'],
                       v1_pairs=r['passage']['assignments']['both_correct'],
                       exact_families=r['v2']['qa']['all']['whole_exact_hits'],gates=r['gates']))
    errors=read('qa_errors/results.json')
    if not errors['complete']:
        raise ValueError('Incomplete answer error diagnostic')
    err={(r['kind'],r['seed']):r for r in errors['rows'] if r['training']=='v2'}
    for r in lm['rows']:
        e=err[r['kind'],r['seed']]
        a=e['all']
        if (e['sha256']!=r['sha256'] or a['correct']!=r['exact'] or a['exact_families']!=r['families']
                or a['forced_families']!=r['choice_families']
                or a['correct']+a['outside']+a['wrong_alternative']!=636):
            raise ValueError('Answer diagnostics disagree with frozen scores')
        r['errors']=a
    data=dict(lm=lm,features=fa,reference=reference['rows'],strict=sr,binding=br,
              repeated=sum(r['errors']['same_answer_families'] for r in lm['rows']),
              correct=sum(r['exact'] for r in lm['rows']),
              names=NAMES,order=list(train.KINDS),validation_only=True)
    if lm['run_init_control']:
        data['init_control']=read('init_control/comparison.json')
    json.dumps(data,allow_nan=False)
    return data


def table(lines,columns,rows):
    lines.extend(['| '+' | '.join(columns)+' |','|---|'+'---:|'*(len(columns)-1)])
    for row in rows:
        if len(row)!=len(columns):
            raise ValueError('Table width')
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')


def caption(r):
    return f"{NAMES[r['kind']]} {r['seed']}"


def label(k):
    return NAMES[k]


def compare_name(c):
    return label(c['left'])+' minus '+label(c['right'])


def markdown(data):
    lm=data['lm']
    rows=lm['rows']
    best=min(lm['means'],key=lambda k:lm['means'][k]['ppl']['prose'])
    passed=[label(k) for k,d in lm['comprehension'].items() if d['passed']]
    result=('The comprehension screen supports further review for '+', '.join(passed)+'.'
            if passed else 'Neither returning model cleared both comprehension checks in every seed.')
    lines=['# Phase 1 · Width 64 on the first v2 wave','',
           f"**{label(best)} had the lowest mean prose perplexity at {lm['means'][best]['ppl']['prose']:.2f}.** "
           +result+' All models remain at 128 tokens of context. No larger run was launched.', '',
           '[Interactive results](index.html) · [Review brief](GEMINI_REVIEW.md) · [Protocol](../../PHASE1.md) · '
           '[Measured results](results.json) · [Reproduction](REPRODUCE.md) · [Legacy cleanup](LEGACY_CLEANUP.md)', '',
           '## Matched language quality','',
           'Nine models trained from scratch. Each saw the same sequence of 10,000,536 v2 targets in 7,002 updates. '
           'All have eight layers, four heads and 922,688 parameters. The signed ReLU model and GELU Transformer '
           'share initial weights within each seed. Semi clips its MLP output weights to zero wherever negative, '
           'both at initialization and after every update. All scores are on validation. No test split was scored.', '',
           'Lower perplexity is better. Means are geometric means across seeds. Prose pools 137,073 tokens '
           'from stories, dialogue and creative writing. Overall includes 218,669 targets and counts exercise prompts. '
           'Answer CE isolates 2,803 answer tokens through the end marker in 636 social and comprehension questions.', '']
    groups=('prose','all','stories','dialogue','creative','exercises')
    def language_row(name,r):
        return [name,*(f"{r['ppl'][k]:.3f}" for k in groups),f"{r['top1']:.2%}",f"{r['answer_ce']:.4f}"]
    table(lines,['Model','Prose','Overall','Stories','Dialogue','Creative','Exercises','Top-1','Answer CE'],
          [language_row(label(k)+' mean',r) for k,r in lm['means'].items()]+[language_row(caption(r),r) for r in rows])
    lines+=['Differences use natural logs. Negative differences favor the first model. The 95% bootstrap intervals '
            'resample the 740 matched validation documents, holding the three trained seeds fixed. '
            'They describe document sampling uncertainty only.', '']
    table(lines,['Prose comparison','101 ΔCE','202 ΔCE','303 ΔCE','Mean ΔCE','Δ PPL','95% interval for ΔCE'],
          [[compare_name(c),*(f'{x:+.5f}' for x in c['paired_ce']['prose']),f"{c['mean_ce']['prose']:+.5f}",
            f"{c['relative_ppl']['prose']:+.2%}",' to '.join(f'{x:+.5f}' for x in c['interval']['ci'])]
           for c in lm['contrasts']])
    if lm['run_init_control']:
        lines+=['The predeclared Semi versus signed ReLU condition held. [Seed-101 initialization control](init_control/README.md).','']
    else:
        lines+=['Semi did not meet the requirement for a fourth initialization control. No such model was trained.','']
    lines+=['## Can a changed fact change the generated answer?', '',
            'Exact answers require greedy generation including the end marker. A family requires every variant '
            'correct. There are 294 two-answer and 12 four-answer families. Counting each unordered pair gives '
            '366 changed-answer pairs. The fixed-question control cannot solve a complete family. '
            'Choice uses likelihood among the family candidates. It provides an easier diagnostic.', '']
    table(lines,['Model','Exact /636','Families /306','v2 pairs /366','Choice /636','Choice families /306',
                 'Choice pairs /366','v1 pairs /139','v1 passage gain (pp)'],
          [[caption(r),r['exact'],r['families'],r['v2_pairs'],r['choice'],r['choice_families'],r['v2_choice_pairs'],
            r['v1_pairs'],f"{100*r['shuffled']['delta']:+.2f}"] for r in rows])
    lines+=['### Same-seed comparison to the original v1-trained model','',
            'Each entry reads earlier → current. Both exact v2 families and v1 pairs must increase in every '
            'seed for a model to clear the screen. The v1 check uses two different passages of equal length, '
            'an identical question and different correct answers. It measures transfer back to the old corpus. '
            'The signed ReLU control has no earlier matched reference. Prior and current models trained from scratch '
            'on different corpora with different update counts and corpus-specific initial biases.', '']
    refs={(r['kind'],r['seed']):r for r in data['reference']}
    transitions=[]
    for r in rows:
        ref=refs.get((r['kind'],r['seed']))
        if ref:
            transitions.append([caption(r),f"{ref['exact']} → {r['exact']}",f"{ref['whole']} → {r['families']}",
                                f"{ref['swaps']['exact_pairs']} → {r['v2_pairs']}",
                                f"{ref['v1_pairs']} → {r['v1_pairs']}",
                                'Both' if ref['whole']<r['families'] and ref['v1_pairs']<r['v1_pairs'] else 'Miss'])
    table(lines,['Model','v2 exact','v2 families','v2 pairs','v1 pairs','Both improved'],transitions)
    lines+=['### Where does free generation fail?', '',
            'Wrong alternative means the model generated a different answer from the same family. '
            'Outside means the response matched none of the candidates exactly, including punctuation and '
            'the end marker. Repeated counts families where the model gave the same known answer after every edit.', '']
    table(lines,['Model','Correct /636','Wrong alternative /636','Outside /636','Repeated /306','All outside /306'],
          [[caption(r), *(r['errors'][k] for k in ('correct','wrong_alternative','outside',
                                                     'same_answer_families','all_outside_families'))] for r in rows])
    lines+=[f"Across nine runs, {data['repeated']} of {data['correct']} correct answers "
            f"({data['repeated']/data['correct']:.1%}) came from families where the model repeated the "
            "same candidate for every passage. Each such family has exactly one correct response. "
            "These counts pool repeated evaluations of the same validation questions.", '',
            '[Complete error analysis](qa_errors/README.md) · [Candidate rankings after passage changes](qa_errors/MENTIONS.md)','',
            '### Question and passage controls', '',
            'Question only removes the passage on v2. The v1 comparison replaces the original passage with a '
            'length-matched alternative for each of 2,909 prompts. Positive log probability gain favors the '
            'correct passage. Both exact columns for v1 count whole answers.', '']
    table(lines,['Model','v2 question only /636','v2 intact /636','v1 shuffled /2909','v1 intact /2909','v1 log probability gain'],
          [[caption(r),round(r['blind']*636),r['exact'],r['shuffled']['control_hits'],r['shuffled']['full_hits'],
            f"{r['shuffled']['logp_gain']:+.4f}"] for r in rows])
    lines+=['## Attention and state geometry','',
            'Effective rank uses the squared singular-value spectrum without centering. Top energy measures '
            'concentration in the first direction. Loss increases after replacing attention updates with their '
            'training means measure the usefulness of input-dependent updates. Positive values indicate a cost.', '']
    table(lines,['Model','L8 rank','Top energy','Median VO 2–8','ΔCE 2–8','ΔCE 3–8'],
          [[caption(r),f"{r['health']['rank']:.2f}",f"{r['health']['top_energy']:.1%}",f"{r['median_vo']:.2f}",
            f"{r['health']['delta_ce']:+.4f}",f"{r['health']['delta_ce_l3']:+.4f}"] for r in rows])
    lines+=['## Feature interventions','',
            'Each row averages three seeds. Positive effects mean removal hurt the measured outcome. Raw '
            'removes the selected units. Adjusted subtracts a control removal after matching perturbation '
            'energy on training prefixes. Specificity additionally subtracts the change on other categories. '
            'CE uses nats per word and mass uses percentage points. Effective counts are out of 256 units '
            'on the word probe. Vocabulary rankings are descriptive.', '']
    table(lines,['Model and layer','Effective units','Selectivity','Raw CE','Adjusted CE','Raw mass','Adjusted mass',
                 'CE specificity','Mass specificity'],
          [[label(k)+' '+title,f"{r['effective']:.2f}",f"{r['selectivity']:+.3f}",
            *(f'{r[m]:+.5f}' for m in METRICS[:6])] for group,title in [('v2_l2_7','L2–7'),('v2_l8','L8')]
            for k,d in data['features'].items() for r in [d[group]]])
    lines+=['[Full v1 and v2 audit by layer and seed](features/README.md) · [Methods](features/METHODS.md) · '
            '[Frozen word list](features/lexicon.json)', '',
            '### Sensitivity to intervention size', '',
            'Training energy matching left differences on validation. A [secondary check](features/DOSE.md) '
            'matched intervention lengths on every prefix in layers 2–7 by reducing the larger edit. '
            'These smaller interventions retain only a fraction of the original energy.', '']
    table(lines,['Model','ΔCE, nats','Δ mass, pp','Energy retained'],
          [[label(k),f"{r['ce']:+.5f}",f"{r['mass_pp']:+.3f}",f"{r['fraction_retained']:.1%}"]
           for k,d in data['features'].items() for r in [d['equal_length']]])
    lines+=['## Strict language model · one seed', '',
            'Both models trained on the same 10,001,748 v1 targets with log-count bias and 3% training label '
            'smoothing. They share the original 0.04 density for V and O and direct output orientation. '
            'Only Q/K sharing changed. Rank and attention are measured on v1.', '']
    table(lines,['Strict model','Weights','Overall','Prose','L8 rank','Top energy','ΔCE 2–8','v2 prose','v1 pairs','v2 pairs'],
          [[r['name'],f"{r['parameters']:,}",f"{r['ppl']:.2f}",f"{r['prose']:.2f}",f"{r['rank']:.2f}",
            f"{r['energy']:.1%}",f"{r['delta_ce']:+.4f}",f"{r['v2_prose']:.2f}",r['v1_pairs'],r['v2_pairs']]
           for r in data['strict']])
    lines+=['[Strict comparison and checks](strict/README.md)', '',
            '## Supervised retrieval · one seed','',
            'These separate models used the same 3,122 updates. The gate requires all six answers correct '
            'on at least 361 of 450 scenes. Changed counts predictions that changed when the owners cycled. '
            'Both counts answers correct under both assignments. The prompt control added 0.25 times mean '
            'next-token prompt loss and preserved the original answer loss.', '']
    table(lines,['Model','Half /450','Final /450','Answers /2700','Middle /900','Changed /2700','Both /2700',
                 'Four owners /450','Gate'],
          [[r['name'],r['half'],r['scenes'],r['correct'],r['middle'],r['changed'],r['both'],r['four'],
            'Pass' if r['passed'] else 'Fail'] for r in data['binding']])
    lines+=['[Binding controls and reference hashes](binding/README.md) · [All fixed-prompt samples](SAMPLES.md) · '
            '[Frozen model scores](scores/)', '']
    return '\n'.join(lines)


def samples(data):
    lines=['# Greedy completions on four fixed prompts','',
           'Every main model receives the same four prompts as the earlier monitor. Each completion ends at the '
           'end marker or after 48 new tokens. The prompt is displayed once above each set. These unfiltered '
           'samples illustrate repetition and coherence. They have no weight in the gate.', '']
    for i,prompt in enumerate(score.PROMPTS):
        lines+=['## '+prompt,'']
        for row in data['lm']['rows']:
            sample=row['samples'][i]
            if sample['prompt']!=prompt:
                raise ValueError('Prompt changed')
            lines += ['**'+caption(row)+'** · '+('ended' if sample['ended'] else '48-token limit'),
                      '','```text',prompt+sample['completion'],'```','']
    return '\n'.join(lines)


def page(data):
    html=Path(__file__).with_name('phase1_view.html').read_text()
    if html.count('/*DATA*/')!=1:
        raise ValueError('Missing template slot')
    return html.replace('/*DATA*/',json.dumps(data,allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))


if __name__=='__main__':
    torch.set_num_threads(1)
    data=collect()
    for name,render in [('README.md',markdown),('SAMPLES.md',samples),('index.html',page)]:
        (ROOT/name).write_text(render(data))
    train.p.write_json(ROOT/'results.json',data)
    print(ROOT)
