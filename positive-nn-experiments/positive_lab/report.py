"""Render local evidence from finished records. Do not launch training or access test texts."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import statistics
from pathlib import Path
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
P=HERE.parent
R=HERE/'runs'
K=('signed','A','B','C')
SEEDS=(17,29,41,53,67)
MAIN=(101,202,303)
TAGS=('growing64','last64','fixed64','mixed64')
NAMES={'signed':'Signed','A':'A · threshold','B':'B · competition','C':'C · tied threshold'}
mean=statistics.mean
med=statistics.median


def read(p):
    return json.loads(p.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, lines):
    tmp=path.with_suffix('.pending')
    tmp.write_text('\n'.join(lines).strip()+'\n')
    tmp.replace(path)


def pct(x):
    return f'{100*x:.2f}%'


def table(out,labels,rows):
    def row(xs):
        return '| '+' | '.join(map(str,xs))+' |'
    out.extend([row(labels),row(['---']+['---:']*(len(labels)-1))])
    for line in rows:
        assert len(line)==len(labels),(labels,line)
        out.append(row(line))
    out.append('')


def records(tag,k,seeds):
    return [read(R/tag/f'{k}_{s}.json') for s in seeds]


def score(rec,s='test',metric='pair'):
    return rec['scores'][s][-1][metric]


def tied(out):
    scores=read(R/'tied_primary/results.json')['summary']['tied_B']
    edits=read(R/'tied_mechanism/results.json')['summary']['tied_B']['attention']
    assert scores['strong_runs']==5 and abs(scores['pair']['median']-.999)<1e-6
    assert abs(edits['blind_swap']['foil']-.9984)<1e-6
    assert abs(edits['blind_divert']['foil']-.2680)<1e-6
    out.extend(['## The fully nonnegative result', '',
        '**Tied B** combines B’s divisive competition with C’s shared matrices. It uses no threshold subtraction. Every measured floating-point output in the forward computation was finite and nonnegative across 10,000 evaluations. Five of five runs passed the original fixed-wording criterion. On 1,000 pairs of prompts per seed, the median was **99.9% of pairs solved**, with a range of 99.5% to 100%. The signed model with the same ties also passed five of five. This follow-up reused the original task after seeing the first results.',
        '', '**A controlled intervention.** Without an answer key or donor story, exchange the attention weights of the two items in both final heads. Tied B now picks the other item 99.84% of the time. Divert the same weight to an earlier word and it picks the other item only 26.80% of the time. These changes match the amount of attention moved. They still differ in the vectors carried by that attention. A separate donor intervention borrows the relative split from the swapped story.',
        '', '**A sharp limit.** Ask about both owners, reverse the clauses and ask again. Tied B’s median fraction of stories with all four answers right was 99.95%. Deleting “kept” from the question brought every seed to zero complete stories. Restoring the original position numbers brought the median back to 99.95%. On a fresh noun split with varied training lengths and mixed clause layouts, just two of five tied B runs passed. Tied signed passed all five.',
        '', '[Forward audit and all seeds](positive_lab/runs/tied_primary/README.md) · [Matched intervention](positive_lab/runs/tied_mechanism/README.md) · [What the intervention controls](positive_lab/MECHANISM_AUDIT.md) · [New split and layout transfer](positive_lab/RETRIEVAL.md)', ''])
    if (R/'transfer/README.md').is_file():
        data=read(R/'transfer/summary.json')
        rows=[]
        for bias in ('learned','constant'):
            cohort=[r for r in data if r['arm']=='tied_B' and r['setting']==bias]
            assert len(cohort)==5
            def value(n,f):
                return pct(med(r['scores'][str(n)][f]['scenes'] for r in cohort))
            rows.append([bias,value(3,'full'),value(3,'by'),value(4,'full'),value(4,'by')])
        out.extend(['### What happens with more people?', '',
            'A separate run trained on two and three owners and three question lengths. Each entry is the median percentage of 400 scenes where every owner was answered correctly in both orders. “by NAME” is shorter than every training question. Four owners is a new count. The first column describes the second layer’s position preference.', ''])
        table(out,['Position bias','3 owners, full','3 owners, by','4 owners, full','4 owners, by'],rows)
        out.extend(['[More owners and shorter queries](positive_lab/runs/transfer/README.md)', ''])
        if (R/'offset_probe/summary.json').is_file():
            probes=read(R/'offset_probe/summary.json')
            measured=[r['results']['3'] for r in probes if r['arm']=='tied_B' and r['setting']=='learned']
            assert len(measured)==5
            def effect(key):
                return pct(med(r[key]['scenes'] for r in measured))
            out.extend(['**Which layer was sensitive to position?** We left the words “by NAME” and the story unchanged. We increased the final query’s distance to the story by two positions, the length of the missing words. For tied B with three owners and learned position preferences, median complete-scene performance went from '+effect('clean')+' to '+effect('first')+' with the correction in layer one, '+effect('second')+' in layer two, and '+effect('both')+' with both corrected. The test uses a known question boundary. It diagnoses the failure on existing prompts. Transfer without this help remains unresolved.', '',
                '[Thirty frozen checkpoints and distance controls](positive_lab/runs/offset_probe/README.md)', ''])


def varied(out):
    if not (R/'varied/README.md').exists():
        return
    cohort=read(R/'varied/summary.json')
    assert len(cohort)==70
    out.extend(['### Can more varied sentences reduce position errors?', '',
        'Two matched training streams use the same 99,900 assignments, questions, targets and word frequencies. In one stream the clauses in a story reuse a form. In the other, the clauses vary in both wording and length. All models answer questions about the same 450 new mixed-form scenes. “Item handled by NAME” is shorter than any question used in training. A scene passes only if all three people are answered correctly in both orders. Five new seeds were paired across training conditions.', ''])
    rows=[]
    for arm in ('tied_B','tied_signed','B','C','A','signed','constant_B'):
        paired=[]
        for regime in ('uniform','mixed'):
            records=sorted((r for r in cohort if r['arm']==arm and r['regime']==regime),key=lambda r:r['seed'])
            assert [r['seed'] for r in records]==[257,269,281,293,307]
            paired.append([r['scores']['3']['brief']['scenes']/450 for r in records])
        change=[y-x for x,y in zip(*paired)]
        rows.append([arm,*(pct(med(xs)) for xs in paired),f'{100*med(change):+.2f}',str(sum(c>0 for c in change))+'/5',
                     str(sum(y>=.90 for y in paired[1]))+'/5'])
    table(out,['Arm','Uniform median','Mixed median','Median change in points','Improved','Mixed at least 90%'],rows)
    out.extend(['The planned comparison is tied B. Constant B fixes its second-layer distance preferences. The other arms are secondary. The final name still marks the query, so following the name to the next noun remains a valid shortcut. [All layouts and counts](positive_lab/runs/varied/README.md) · [Plan](positive_lab/VARIED.md)',''])
    if (R/'three_way/README.md').is_file():
        scores=read(R/'three_way/results.json')['summary']
        def comparison(arm):
            return next(r['medians'] for r in scores if (r['arm'],r['regime'],r['frame'])==(arm,'mixed','brief'))
        pos,ref=comparison('tied_B'),comparison('tied_signed')
        out.extend([f"**Does steering still work?** Move attention from the most attended item to each of the other two items in turn, keeping total item attention fixed. On the three-person short questions with mixed training, the median share of prompts that followed both edits was {pct(pos['both'])} for tied B and {pct(ref['both'])} for tied signed. This includes the original mistakes. The two-item result did not transfer reliably.",'',
                    '[Redirecting attention to two different nouns in the same scene](positive_lab/runs/three_way/README.md)',''])



def memory(out,brief=False):
    if not (R/'scope/README.md').is_file():
        return
    data=read(R/'scope/summary.json')
    def group(arm):
        cohort=[x for x in data['records'] if x['arm']==arm]
        assert len(cohort)==5
        return cohort
    def rate(arm,case):
        return pct(med(r['scores'][case]['scenes']/r['scores'][case]['n_scenes'] for r in group(arm)))
    key='positive_sentence'
    own=group(key)
    swaps=pct(med(r['swap']['all_twelve']/r['swap']['n_scenes'] for r in own))
    out.extend(['## Learning which item belongs to whom','',
        f"We trained a separate {own[0]['parameters']:,}-parameter nonnegative memory. Each word gets an address from the preceding words in its sentence. It compares the last name in the question with those addresses and reads the answer. The last position is reserved for the name. A version using all preceding words also solved 450/450 original three-person scenes in every seed. Explicit sentence boundaries gave no benefit on that comparison.", '',
        f"On fresh noun pairs, it solved **{rate(key,'brief3')}** of three-person scenes and **{rate(key,'brief4')}** of four-person scenes. After exchanging two names, **{swaps}** of three-person scenes had all twelve answers right across the two versions. The signed memory scored {rate('signed_sentence','brief3')} on the original three-person scenes. These are five-seed medians across 450 scenes per condition.", ''])
    if brief:
        out.extend([f"An unrestricted version with access to every preceding word also scored {rate('positive_all','brief3')} on the original three-person scenes. The experiment found no benefit from a sentence boundary there. [All results and examples](positive_lab/runs/scope/README.md)",''])
    else:
        prompts=data['examples']
        for case in ('brief3','swap3'):
            first=prompts[case][0]
            out.extend(['> '+first['prompt'].replace(' .','.'), '>', '> First seed predicted **'+own[0]['example'][case][0]+'**. Expected **'+first['target']+'**.', ''])
        rows=[]
        for arm in ('positive_sentence','positive_six','positive_all','signed_sentence','signed_six','signed_all','tied_B','signed'):
            rows.append([arm,*(rate(arm,c) for c in ('brief3','brief4','gap6','gap7','joined3'))])
        table(out,['Arm','Three','Four','Gap six','Gap seven','Joined'],rows)
        out.extend(['Gaps count positions from person to object. Joined replaces a single period with “and” while keeping the word positions fixed. The last two rows are two-layer decoders trained on the same assignments. The study changes architecture and introduces a strong assumption about the query. It cannot show a general advantage from positivity.', '',
               '[Investigation and hashes](positive_lab/runs/scope/README.md) · [Design](positive_lab/SCOPE.md) · [Data and controls](positive_lab/SCOPE_DATA.md)',''])
    if (R/'action/results.json').exists():
        tests=[x for x in read(R/'action/results.json')['records'] if x['arm']==key]
        assert len(tests)==5 and all(x['challenge']['scenes']==0 for x in tests)
        out.extend(['**When one person handled two items, this result disappeared.** The original model solved zero of 450 scenes in every run. It had been trained on one item per person. Changing the verb in the question rarely changed its prediction. [Test with two actions](positive_lab/runs/action/README.md)',''])
    if (R/'compose/README.md').is_file():
        records=read(R/'compose/summary.json')['records']
        assert len(records)==40
        def fraction(sign,mode,regime,case):
            group=[r['scores'][case] for r in records if (r['sign'],r['mode'],r['regime'])==(sign,mode,regime)]
            assert len(group)==5
            return pct(med(x['scenes']/x['n_scenes'] for x in group))
        out.extend([f"**A new training comparison.** A new memory trained from scratch on a separate dataset with four facts per story. It receives the question separately and adds its word vectors without using their order. The nonnegative model trained with two items per person solved {fraction('positive','whole','repeated','novel4')} of scenes where one person and verb had never appeared together in training. The one-item training control also solved {fraction('positive','whole','unique','novel4')}, so repeating people during training gave no gain. Both controls that read just the final name scored zero complete novel scenes. Each figure is a five-seed median over 400 scenes, each requiring eight answers. [Learning the action](positive_lab/runs/compose/README.md)",''])
    if (R/'word_units/README.md').is_file():
        edits=read(R/'word_units/results.json')['repeatability'][key]
        assert not edits['4']['reproducible'] and len(edits['8']['reproducible'])==25
        out.extend(['### Do the object names depend on separate units?', '',
           'In the single-item memory we used validation data to select a different set of output features for each noun. Removing four out of 48 dropped target recall by 39.90 percentage points on average. **No noun met the four-feature criterion in four of five runs.** Removing eight, a secondary test, eliminated recall of all 25 targeted nouns when each was tested separately. Accuracy on the other nouns stayed unchanged. Matched control edits did not cause the loss. [What changed](positive_lab/runs/word_units/README.md)',''])
        if not brief:
            out.extend(['These coordinates are in the retrieved content vector just before decoding, where a word can be represented directly. The masks can overlap, and different runs can assign different coordinates. The eight-coordinate edit removed 90.23% of the target’s squared signal compared with 2.04% for its pooled-activity control. The signed model lost no recall under this edit. The original models also differed in how sparse their initial weights were. A concentrated output code does not by itself show a dedicated semantic circuit.', ''])
        if (R/'init_control/README.md').exists():
            control=read(R/'init_control/results.json')['summary']
            assert all(x['min_scenes']==1 for x in control.values())
            def qualifies(tag):
                return len(control[tag]['8']['repeated']['qualified'])
            out.extend(['**Does positivity matter after matching initialization?** We fixed the eight-coordinate test before fitting 20 new models on a fresh split. Both models in each pair began with exactly the same weights. One could learn negative entries. All 20 models got every original question right. A noun passed when at least four seeds lost at least 50 points of recall, lost at most five points on other answers and lost 25 points more target recall than the control edit.', ''])
            table(out,['Starting weights','Nonnegative throughout','Negative values allowed'],[[k.title(),str(qualifies(k+'_projected'))+'/25',str(qualifies(k+'_free'))+'/25'] for k in ('dense','sparse')])
            out.extend(['The dense nonnegative runs lost 62.50 points of recall for the targeted noun on average with no accuracy drop on other answers. The control matched pooled activity. It removed only 4.46% of the target signal energy compared with 77.91% for the selected coordinates. Projection and the choice of initializer changed concentration in this architecture. The sparse initializer also changed the weight distribution and boosted individual entries. [Initialization control and exact thresholds](positive_lab/runs/init_control/README.md)',''])



def binding(out):
    rows=[]
    mechanism=read(R/'mechanism'/'results.json')['runs']
    for k in K:
        rec=records('primary48',k,SEEDS)
        for s,x in zip(SEEDS,rec):
            assert x['kind']==k and x['seed']==s and x['params']==41720
            assert x['config']['steps']==600 and x['training_examples_seen']==38400
            assert all(l['never_fired']==0 for l in x['scores']['test'])
            linked=next(m for m in mechanism if m['kind']==k and m['seed']==s)
            assert linked['sha256']==digest(R/'primary48'/f'{k}_{s}.pt')
            assert abs(linked['attention']['clean']['correct']-score(x,metric='accuracy'))<1e-6
        p=[score(x) for x in rec]
        correct=sum(round(score(x,metric='accuracy')*2000) for x in rec)
        wins=sum(score(x)>=.90 and score(x,metric='accuracy')>=.95 for x in rec)
        rows.append([NAMES[k],f'{correct:,} / 10,000',*(f'{100*v:.1f}%' for v in p),f'{wins} / 5'])
    table(out,['Model','Answers right',*(str(s) for s in SEEDS),'Strong runs'],rows)
    out.extend(['The five seed columns give the percentage of **pairs** answered correctly. A strong run needs at least 90% of pairs and 95% of individual questions. Four strong runs out of five qualified as repeatable under the [protocol](positive_lab/PROTOCOL.md). Every model had 41,720 parameters, two layers and 600 updates. Each training seed was evaluated on the same 2,000 prompts, covering just 25 held-out noun pairs. The model could choose any of 50 words. A first-item rule gets half the individual answers and zero pairs.',
    '', '### What made the answer change?', '',
    'In C, exchanging how the last two attention heads split their weight between the two items made **all 10,000 predictions select the other item**. A same-answer control retained 9,999 correct. The intervention borrows a signal from the opposite answer and changes more attention than the control. It identifies a way to steer the final choice. The process that found the right owner is still open.',
    '', 'Silencing four noun-selective units weakened C’s answer margin by 0.609 logits on average, versus 0.002 for unrelated units. Accuracy stayed at 99.99%. Removing the entire feedforward update still gave C at least 99.9% paired success in every run. Removing attention left all four designs at zero complete pairs. Every primary network used all its feedforward units somewhere on the test prompts. Activity alone is a weak test of usefulness.',
    '', '[Interventions and controls](positive_lab/runs/mechanism/README.md) · [All 20 checkpoints and scores](positive_lab/runs/primary48/) · [Scale and transfer tables](positive_lab/RETRIEVAL.md)',''])
    c=[m for m in mechanism if m['kind']=='C']
    assert all(m['attention']['both']['foil']==1 for m in c)
    assert sum(round(m['attention']['both_same_slot']['correct']*2000) for m in c)==9999
    assert all(round(score(x,'test_no_mlp'),3)>=.999 for x in records('primary48','C',SEEDS))
    out.extend(['### The failure that matters most','',
    'Ask about both people and then reverse the clauses. Across 1,892 distinct stories, C’s median score for getting all four answers right was 100%. Shortening “Item kept by Nina” to “Item by Nina” dropped it to **0.053%**. Keeping the shorter words but restoring the original position numbers recovered 100%. The signed model retained 94.87% on the shortened question.',
    '', 'Training C with two question lengths recovered 100% median on new wording at a familiar length. At two unseen shorter lengths the median was zero. Removing the second layer’s distance preference recovered 27.96% at 12 tokens. The signed control reached 99.42% there. The effect depends on how the question is phrased and positioned.',
    '', '[Frozen model stress test](positive_lab/runs/controls/stress.json) · [Length training](positive_lab/runs/distance/summary.json) · [Distance controls](positive_lab/runs/spacing/README.md)',''])


def retrieval():
    lines=['# What survived a change of scale or wording?', '',
           'These comparisons follow the [main two-layer experiment](../MORNING_REPORT.md). They are exploratory. All rows include unsuccessful training runs.', '',
           '## How many layers?', '',
           'Each cell gives the percentage of complete pairs for seeds 17, 29 and 41 in order. All retrieval runs use 600 updates. The extra-loss row allocates 10% to the first exit. Width and depth change both parameter count and optimization. A one-layer failure here leaves open whether other one-layer designs could solve the task.', '']
    rows=[]
    for tag,name in [('width48_depth1','1 layer × 48'),('width24_depth2','2 × 24'),('primary48','2 × 48'),('width96_depth2','2 × 96'),('width48_depth4','4 × 48'),('width48_depth2aux','2 × 48 with early loss')]:
        row=[f'[{name}](runs/{tag}/)',f"{records(tag,'C',(17,))[0]['params']:,}"]
        for k in K:
            row.append(' / '.join(f'{100*score(x):.1f}' for x in records(tag,k,SEEDS[:3])))
        rows.append(row)
    table(lines,['Setting','Parameters',*K],rows)
    lines+=['All four one-layer models failed to solve both assignments together across all three seeds. At 11,672 parameters, C reached at least 97% on this measure across all three seeds. Two of three four-layer C runs fell below 1%. More layers alone did not reliably help.', '',
            '## Two layouts, same distance', '',
            'New training runs with 24,000 prompts and 1,000 updates. Both clauses were active or both were inventory entries. The mixed condition combines one of each. Score requires both names and both orders correct. Each entry is the median over the same five seeds, with extremes shown for transfer. There are 500 groups per split. Both layouts have fixed lengths.', '']
    rows=[]
    for k in K:
        rec=records('flex48',k,SEEDS)
        scores=[score(x,'stress','four') for x in rec]
        rows.append([k,pct(med(score(x,'test','four') for x in rec)),pct(med(scores)),pct(min(scores)),pct(max(scores))])
    table(lines,['Model','Familiar layouts','Mixed layouts','Mixed min','Mixed max'],rows)
    lines+=['[Data generator](../curriculum/flex.py) · [Per-seed results](runs/flex48/)', '',
            '## A fresh split and varied lengths', '',
            'A second experiment changes the split seed, question lengths and all training seeds. It compares untied and tied factors in a new setting. Tied B keeps C’s nonnegative factors and replaces subtraction and ReLU with division. Tied signed uses signed factors with ReLU. Differences between these two controls can come from initialization and nonlinearities as well as sign. Every model has 41,720 parameters. All scores below require all four answers. The last two columns use lengths never seen in training.', '']
    rows=[]
    for k in ('signed','B','C','tied_B','tied_signed'):
        rec=records('tying',k,(83,97,109,127,149))
        scores=[score(x,'original','four') for x in rec]
        v=[pct(med(score(x,s,'four') for x in rec)) for s in ('ordinary','original','short','new_12','name_only')]
        rows.append([k,f"{sum(s>=.9 for s in scores)}/5",*v])
    table(lines,['Arm','≥90% mixed','Familiar','Mixed 14','Mixed 13','Mixed 12','Mixed 11'],rows)
    lines+=['Columns after the run count are medians across seeds. A high familiar-layout score can coexist with poor mixed-layout performance. Signed tied factors also solve the mixed task reliably, so the original C result cannot be attributed to the sign constraint alone.', '',
            '[Design](TYING.md) · [Every seed](runs/tying/)', '']
    for tag,title in [('tied_primary','Tied factors on the original prompts'),('b_curriculum','A curriculum for B')]:
        if (R/tag/'README.md').is_file():
            lines.extend([f'[{title}](runs/{tag}/README.md)',''])
    save(HERE/'RETRIEVAL.md',lines)


def collect(tags=TAGS):
    out={}
    for tag in tags:
        for path in (R/tag).glob('*_s[1-4].json'):
            if not path.with_suffix('.pt').is_file():
                continue
            d=read(path)
            assert d['sha256']['network.py']==digest(HERE/'network.py')
            assert d['sha256']['progression.py']==digest(HERE/'progression.py')
            assert d['sha256']['manifest.json']==digest(P/'corpus_v1/data/manifest.json')
            assert d['settings']['tag']==tag and d['settings']['limit'] is None
            assert d['targets']==(1000119,2000356,3000381,4000892)[d['stage']-1]
            out[tag,d['kind'],d['seed'],d['stage']]=d
    return out



def language_rows(scores):
    rows=[]
    for k in ['unigram','previous-token',*K,'tied_B','tied_signed']:
        base=k in ('unigram','previous-token')
        group='baseline' if base else ('tied64' if k.startswith('tied_') else 'growing64')
        cohort=[x for x in scores if x['model']==k and x['group']==group]
        if k.startswith('tied_') and not cohort:
            continue
        if base:
            assert len(cohort)==1
        else:
            assert sorted(x['seed'] for x in cohort)==list(MAIN), f'Incomplete or repeated seeds for {k}'
        values=[r['aggregate'] for r in cohort]
        vals=[mean(y[m]['ppl'] for y in values) for m in ('all','prose','exercises')]
        rows.append([k,*(f'{v:.2f}' for v in vals),pct(mean(y['all']['accuracy'] for y in values))])
    return rows


def language(out,runs):
    latest=R/'final_exam'/'results.json'
    main=[x for key,x in runs.items() if key[0]=='growing64']
    out.extend(['## Can the same designs learn from stories?', '',
    f'**{len(main)} of 48 primary training stages saved.** Each of four models trains from scratch with three seeds. Each complete run sees all 10,001,748 tokens once. The shared vocabulary has 4,096 tokens. Adding two blocks at a time grows the model from 590,337 to 656,385, 722,433 and 788,481 parameters. Earlier layers keep learning. The last layer gets 80% of the prediction loss and one randomly chosen earlier layer gets 20%. Training uses only previous batches to update firing thresholds.', ''])
    if latest.is_file():
        scores=read(latest)['results']
        rows=language_rows(scores)
        out.extend(['### Held-out language results','',
                    'Every row covers all 257,515 test targets. Smaller perplexity means the next token was less surprising. The model rows average three final eight-layer runs equally. Each seed combines stages by token count before converting to perplexity. The exercise measure includes question text.', ''])
        table(out,['Model','Perplexity','Story prose','Exercises','Next token correct'],rows)
        out.extend(['[Results by seed and stage](positive_lab/runs/final_exam/README.md) · [Test gate and frequency baselines](positive_lab/final_exam.py)',''])
    else:
        out.extend(['The final language test is locked until all 12 primary runs have saved their eight-layer checkpoints. The following scores are validation results.', ''])
    for split in ('test','val'):
        file=R/'qa_exam'/split/'summary.json'
        if not file.exists():
            continue
        qa=read(file)
        base=qa['baseline']['metrics']['all']
        sample='validation' if split=='val' else 'held-out test'
        out.extend(['### Can it answer whole questions?', '',
            f"All {base['n']:,} short {sample} questions count. Exact answers must include the correct punctuation and end marker. All {base['groups']} groups require every related answer to be correct. The frequency baseline gets the task category as a hint and emits the most common training answer for it. The models receive only the prompt. Scores are means over completed seeds.",''])
        qa_rows=[['Task majority','—',pct(base['exact']),pct(base['group_exact'])]]
        for kind in K:
            subset=[r['metrics']['all'] for r in qa['checkpoints'] if r['model']['model']==kind]
            if subset:
                qa_rows.append([kind,len(subset),pct(mean(q['exact'] for q in subset)),pct(mean(q['group_exact'] for q in subset))])
        table(out,['Predictor','Seeds','Exact','Whole groups'],qa_rows)
        out.extend([f'[All tasks and lessons](positive_lab/runs/qa_exam/{split}/README.md)',''])
        break
    out.extend(['### What changes as the network grows?', '',
        'Mean final-exit validation perplexity for each lesson. Compare models **within** a column. Each column uses different text. Parentheses give the number of finished seeds. Silence counts feedforward units that never exceeded 0.000001 on any scored token, summed over the latest stage shown for each model. The unit count includes all its layers and completed seeds.', ''])
    rows=[]
    for k in K:
        row=[NAMES[k]]
        last=[]
        for s in range(1,5):
            group=[v for v in main if v['kind']==k and v['stage']==s]
            if group:
                last=group
            row.append(f"{mean(x['validation']['layers'][-1]['ppl'] for x in group):.2f} ({len(group)})" if group else '—')
        items=[l for v in last for l in v['validation']['layers']]
        row.append(f"{sum(l['silent'] for l in items)} / {sum(l['units'] for l in items):,}")
        rows.append(row)
    table(out,['Model','2 layers','4 layers','6 layers','8 layers','Silent'],rows)
    out.extend(['[Progressive trainer](positive_lab/progression.py) · [Training curves and exit-by-exit validation](positive_lab/runs/growing64/)',''])
    path=R/'exams/growing64/summary.json'
    if path.is_file():
        checks=read(path)['checkpoints']
        common=[s for s in range(1,5) if all(f'{k}_101_s{s}' in checks for k in K)]
        if common:
            stage=max(common)
            out.extend(['### Betty and the red dog', '',
                '> Betty has a jar of sugar. Sam is her brother. Betty hides the jar in a box. Red is a little red dog. Red taps the box with his paw. Sam looks inside.', '',
                f'**What was Betty keeping?** The expected answer is sugar. Below are the first seed’s unedited continuations at {stage*2} layers, trimmed at 16 tokens. We reserved Betty, Sam and sugar from training. This is a difficult transfer probe. The other columns count exact answers including punctuation and the stop token across 126 short diagnostics and a separate 64 familiar-format validation questions. The final column allows two answer candidates and requires getting both assignments right.', ''])
            rows=[]
            for k in K:
                stem=f'{k}_101_s{stage}'
                data=read(path.parent/(stem+'.json'))
                case=data['rows'][0]
                assert case['answer']=='sugar'
                msg=case['completion'].strip().replace('|','∣').replace('\n',' ↵ ').replace('`','’') or '∅'
                sm=data['summary']
                item=sm['contrast/identify_item']
                rows.append([k,'`'+msg+'`',round(sm['diagnostic/all']['greedy_exact'][-1]*126),
                             round(item['greedy_exact'][-1]*64),round(item['all_correct'][-1]*32)])
            table(out,['Model','Betty response','Exact / 126','Items / 64','Both / 32'],rows)
            out.extend(['[All model responses and per-layer scores](positive_lab/runs/exams/growing64/) · [Scoring definitions](positive_lab/examiner.py) · [Diagnostic prompts](corpus_v1/diagnostics.jsonl)', ''])
    out.extend(['### What did layered learning contribute?', '',
        'Each control changes one choice. The table gives the change in stage-four validation loss in nats per token relative to growing with early losses, paired by seed. Negative values favor the alternative. The fixed network spends more compute. Every full comparison uses the same 8,102 updates and the same targets.', ''])
    rows=[]
    for t,name in zip(TAGS[1:],('Only the last layer predicts','Eight layers throughout','Mixed lesson order')):
        row=[name]
        for k in ('signed','B','C'):
            diff=[]
            for seed in MAIN:
                a,b=runs.get((t,k,seed,4)),runs.get((TAGS[0],k,seed,4))
                if a and b:
                    diff.append(a['validation']['layers'][-1]['ce']-b['validation']['layers'][-1]['ce'])
                else:
                    diff.append(None)
            row.append(' / '.join(f'{v:+.3f}' if v is not None else '—' for v in diff))
        rows.append(row)
    table(out,['Control','Signed','B','C'],rows)
    out.extend(['Entries are in seed order 101, 202, 303. [Control plan](positive_lab/CONTROLS.md) · [Shuffle verification](positive_lab/runs/mixed64/schedule.json)', ''])


def extensions(out):
    out.extend(['### Additional checks','',
        'A separate 20-run test changed only the order of early copying lessons and two-owner examples. B passed once in five when simple examples came first and three times when the lessons were interleaved. The effect changed direction across seeds. [Copying curriculum analysis](positive_lab/runs/b_curriculum/README.md)',
        '', 'The new [matched social challenge](corpus_v1/social_challenge/README.md) contains 768 development and 1,536 reserved questions. Within each group the word and token counts are identical. Any classifier using counts alone is limited to 25% for the four statement types and 50% for belief location. The stories still state beliefs explicitly.', ''])
    for name,ref in [('Development social scores','social_exam/growing64/dev/README.md'),
                     ('Reserved social scores','social_exam/growing64/reserved/README.md'),
                     ('Context beyond the last token','context_check/README.md')]:
        if (R/ref).is_file():
            out.extend([f'[{name}](positive_lab/runs/{ref})',''])
    if (R/'long_context/README.md').is_file():
        out.extend(['[Context beyond four and eight tokens](positive_lab/runs/long_context/README.md)',''])
    social=R/'social_exam/growing64/reserved/summary.json'
    if social.exists():
        rows=[]
        scored=read(social)['checkpoints']
        for k in K:
            cohort=[r['metrics'] for r in scored if r['model']['model']==k]
            assert len(cohort)==3
            row=[k]
            for task in ('statement_kind','belief_location'):
                row += [pct(mean(x[task]['forced'] for x in cohort)),pct(mean(x[task]['all_correct'] for x in cohort))]
            rows.append(row)
        out.extend(['**Reserved challenge.** Each model chooses among four labels or two locations. Whole-group scores require all four statements or all eight location queries right. Results are means over the three seeds.',''])
        table(out,['Model','Statements','Quartets','Locations','Groups of eight'],rows)
    ctx=R/'context_check/summary.json'
    if ctx.is_file():
        rows=[]
        data=read(ctx)['checkpoints']
        for k in K:
            row=[k]
            for s in range(1,5):
                values=[x['total']['gain'] for x in data if x['kind']==k and x['stage']==s]
                row.append(f'{mean(values):+.3f} ({len(values)})' if values else '—')
            rows.append(row)
        out.extend(['**Does the model use earlier words?** Keep the last input token, position, lesson, source and mode identical. Shuffle the next-token labels inside those groups. The table shows how much the original context reduced loss in nats per token on the same 189,920 validation targets throughout. Seed counts are in parentheses. A last-token-only control scores zero. Positive gains can arise from short phrases or punctuation alone.', ''])
        table(out,['Model','2 layers','4 layers','6 layers','8 layers'],rows)
    suffix=R/'long_context/summary.json'
    if suffix.is_file():
        measurements=read(suffix)['checkpoints']
        rows=[]
        for kind in K:
            subset=[x for x in measurements if x['kind']==kind and x['stage']==4]
            if subset:
                rows.append([kind,len(subset),*(f"{mean(x['suffix'][n]['total']['gain'] for x in subset):+.4f}" for n in ('4','8'))])
        if rows:
            out.extend(['**What about earlier context at eight layers?** Repeat the same check holding the last four or eight input tokens identical. The groups cover different subsets of validation, 35.5% and 17.7% respectively. Compare models within a column. Many next tokens coincide by chance.', ''])
            table(out,['Model','Seeds','4 tokens fixed','8 tokens fixed'],rows)
    observed=[]
    for kind in ('tied_B','tied_signed'):
        row=[kind]
        for i in range(1,5):
            cohort=[read(path) for path in (R/'tied64').glob(f'{kind}_*_s{i}.json')]
            row.append(f"{mean(x['validation']['layers'][-1]['ppl'] for x in cohort):.2f} ({len(cohort)})" if cohort else '—')
        observed.append(row)
    out.extend(['**Does tying carry over to next-token prediction?** These additional runs use the same curriculum, growth and early prediction losses. Numbers are mean stage-specific validation perplexities, with completed seeds in parentheses.', ''])
    table(out,['Exploratory arm','2 layers','4 layers','6 layers','8 layers'],observed)
    out.extend(['[Tied language trainer](positive_lab/tied_lm.py) · [Saved stages](positive_lab/runs/tied64/)', ''])


def replication(out):
    f=R/'replication/first_pass.json'
    current=P/'gemini_stability/results.json'
    if not f.is_file():
        return
    out.extend(['## Why dead units were only part of the problem','',
        'The old 6.3M-parameter Colab models had a structural failure. At the saved weights 3,825 of 4,096 A units and 6,819 of 10,240 C units could never reach their thresholds. Validation perplexity was 49.28 and 48.70, respectively. A smoothed previous-token predictor scored 47.48 and the signed model scored 15.82. The old data and tokenizer differ from this pilot.', '',
        'In a separate implementation Gemini tested two-layer, roughly 437,000-parameter networks on 300,545 first-stage tokens with two seeds. In the first pass, stabilization restored activity but attention updates became extremely small. The values below are mean validation perplexities. The implementation uses a signed attention mask. Its B label refers to the divisive activation.', ''])
    rows=[]
    for source,label in [(f,'First pass'),(current,'Revised pass')]:
        if not source.exists() or (source==current and digest(source)==digest(f)):
            continue
        data=read(source)
        if data['meta']['args']['steps']!=240 or data['meta']['args']['seeds']!=[42,137]:
            continue
        vals=data['summary_by_variant']
        row=[label]+[f"{vals[k]['val_ppl_mean']:.2f}" if k in vals else '—' for k in
                      ('signed','A_raw','A_stab','B_div','C_raw','C_stab')]
        rows.append(row)
    table(out,['Run','Signed','A raw','A stabilized','B','C raw','C stabilized'],rows)
    out.extend(['[Original checkpoint audit](corpus_v1/checkpoint_audit.json) · [Prior baselines](corpus_v1/pilot_reference.json) · [Gemini first pass](positive_lab/runs/replication/first_pass.json) · [Gemini report](gemini_stability/REPORT.md)', ''])


def followup(out):
    matched=[read(path) for path in sorted((R/'answer_loss').glob('*.json')) if path.stem.endswith(('_101','_202','_303'))]
    if not matched:
        return
    out.extend(['## Would focusing the loss on the answers help?', '',
                'In an exploratory continuation, we took each eight-layer checkpoint and replayed the same 24,576 existing training questions twice from the same starting weights. Each independent run used 1,024 updates. One scored all 958,054 positions. The other scored only the 94,349 answer tokens. These scores are on the previously inspected validation questions. They remain separate from the frozen test results.', '',
                'Entries are mean exact matches on 3,088 questions. The last two columns require every answer in a matched group. A gain on individual answers can come from repeating a common label or learning the punctuation.', ''])
    rows=[]
    for k in (*K,'tied_B','tied_signed'):
        cohort=[x for x in matched if x['kind']==k]
        if not cohort:
            continue
        def result(arm,metric):
            return pct(mean(x[arm]['scores']['all'][metric] for x in cohort))
        rows.append([k,len(cohort),*(result(arm,'exact') for arm in ('original','whole','answer')),
                     *(result(arm,'group_exact') for arm in ('whole','answer'))])
    table(out,['Arm','Seeds','Before','Whole','Answer','Whole groups','Answer groups'],rows)
    out.extend(['[Design](positive_lab/ANSWER_LOSS.md) · [Changes by seed and prose tradeoffs](positive_lab/runs/answer_loss/README.md)',''])
    if (R/'evidence_check/README.md').exists():
        out.extend(['[Removing and exchanging the evidence](positive_lab/runs/evidence_check/README.md)',''])


def steering_result(out, short=False):
    path=R/'owner_steering/summary.json'
    if not path.exists():
        return
    results=read(path)
    records=results['records']
    assert len(records)==20 and results['pairs']==500
    assert digest(path.parent/'predictions.npz')==results['sha256']
    assert all(row['pass'] for row in records if row['arm']=='dense_projected')
    def rate(key='boost',arm='dense_projected',field='redirect'):
        series=[row['scores'][key][field] for row in records if row['arm']==arm]
        assert len(series)==5
        return pct(mean(series)/results['pairs'])
    link='[Paired steering test](positive_lab/runs/owner_steering/README.md)'
    if short:
        out.extend([f"**Can we redirect the answer?** Adding eight values from another person’s learned name vector made the memory follow that person’s item on **{rate()}** of story pairs, versus {rate('rotate')} after rotating those values. Signed models reached {rate(arm='dense_free')}. The edit supplied a name, never an item. {link}",''])
        return
    ex=results['example']
    out.extend(['### Can a boost steer the answer before retrieval?', '',
        'We froze the same 20 word memories and created 500 new pairs. In each pair two people trade objects. A third person keeps the same object. We always ask about this third person. Before attention runs, we boost the question with the eight largest entries by magnitude from another person’s learned name vector. That person is specified in advance. The edit uses no object label and leaves all weights unchanged.', '',
        '> '+ex['prompts'][0].replace(' .','.'), '>', '> '+ex['prompts'][1].replace(' .','.'), '',
        f"In this first pair, the first dense nonnegative model originally answered **{' / '.join(ex['clean'])}**. Boosting {ex['name']} made it answer **{' / '.join(ex['boost'])}**. This is deliberately wrong for the original question. To count as a successful intervention, both original answers must be right and both edited answers must track the named person’s changing item.",'',
        f"Across five dense nonnegative runs, the boost redirected **{rate()}** of pairs, versus {rate('rotate')} for a rotation that preserved the added vector’s length. Boosting a name missing from the story preserved {rate('absent',field='retained')} of pairs. Dense signed models also redirected {rate(arm='dense_free')}. The architecture supplies an explicit query slot. The result shows causal control over a known lookup, with little evidence here for a unique advantage of nonnegativity. {link} · [Protocol](positive_lab/OWNER_STEERING.md)",''])


def control_results(out, short=False):
    path=R/'control_audit/summary.json'
    if not path.is_file():
        return
    data=read(path)
    assert data['final_exam_sha256']==digest(R/'final_exam/results.json')
    assert data['runs']==45 and data['stages']==180
    pairs=data['pairs']
    assert all(x<0 for group in pairs.values() for x in group['mixed64']['test_ce'])
    assert all(x>0 for name in ('B','C') for x in pairs[name]['fixed64']['val4'])
    b,c=pairs['B'],pairs['C']
    assert all(x>0 for x in c['last64']['val4'])
    assert all(x>0 for x in c['mixed64']['val4']) and all(x<0 for x in b['mixed64']['val4'])
    link='[Matched controls](positive_lab/runs/control_audit/README.md)'
    if short:
        out.extend([f"**Layer growth helped B and C** on fourth-lesson validation across all three seeds. Adding early predictions also helped C consistently. Shuffling lessons improved pooled test perplexity for all nine comparisons, including B from {b['growing64']['mean_ppl']:.2f} to {b['mixed64']['mean_ppl']:.2f}. {link}",''])
        return
    out.extend(['### Should we keep the curriculum?', '',
      'Keep depth growth and lesson order separate. Growing from two layers helped B and C on fourth-lesson validation in all three seeds. The signed model did better with all eight layers from the start. Predicting at earlier layers helped C on every seed. B and signed showed mixed results on that check.', '',
      'Mixing the lessons helped B on the planned last-lesson measure and hurt C. On the secondary test pooling all four lessons, shuffling improved all three models in every seed. For C and signed, improvements on the first three lessons outweighed worse average performance on the last. This could reflect how recently each lesson appeared.', ''])
    table(out,['Mean pooled test perplexity','Growing, staged','Final loss only','Fixed depth','Shuffled lessons'],
          [[k,*(f"{group[t]['mean_ppl']:.2f}" for t in TAGS)] for k,group in pairs.items()])
    out.extend([f"{link} · [All 45 models and two baselines](positive_lab/runs/final_exam/README.md). We verified 180 training records and all 45 final weight files against the saved scores. Each run used the same number of targets. Summed training-stage time was {data['summed_seconds']/3600:.2f} hours for these 45 runs. Jobs overlapped, so that sum exceeds elapsed time. It excludes the separate ablations and evaluations.",''])


def category_probe(out, short=False):
    path=R/'noun_probe/results.json'
    if not path.is_file():
        return
    data=read(path)
    assert len(data['records'])==60
    m={(r['arm'],r['stage'],r['seed'],v['layer'],v['position']):v
       for r in data['records'] for v in r['readouts']}
    def rate(k,layer,pos,method='main'):
        return mean(m[k,4,s,layer,pos][method]['accuracy'] for s in MAIN)
    freq=data['frequency'][-1]['by_stage']['accuracy']
    link='[All layers and seeds](positive_lab/runs/noun_probe/README.md)'
    if short:
        out.extend([f"**Can we read a category?** For 64 familiar nouns, an external classifier identified the category from B’s embeddings with {rate('B',0,'noun'):.1%} accuracy. Four tokens later at layer eight, it scored {rate('B',8,'period'):.1%}. Chance was 12.5% and lesson frequencies alone gave {freq:.1%}. {link}",''])
        return
    out.extend(['### Can we recognize an apple as food from the hidden states?', '',
        'An external classifier learned eight categories from other nouns. We tested it on different words and sentence frames, including “Maya saw the apple in the picture.” Each noun was held out from its classifier’s examples. The underlying language model had already seen these words. The primary measurement is the final period, four tokens after the noun. All scores average three seeds.',''])
    table(out,['Model','Input noun','Noun at layer 1','Noun at layer 8','Period at layer 8','Period after template adjustment'],
          [[k,*(f'{v:.1%}' for v in (rate(k,0,'noun'),rate(k,1,'noun'),rate(k,8,'noun'),rate(k,8,'period'),rate(k,8,'period','adjusted')))] for k in K])
    out.extend([f'Chance is 12.5%. Using just four training counts per noun recovered {freq:.1%} of categories. The primary score stayed below this baseline in every model. Allowing the classifier to adjust to the test sentence frames changes the result substantially for signed and B. This experiment measures how easily a signal can be read under specific conditions. A poor score does not rule out other representations. {link} · [Protocol](positive_lab/NOUN_PROBE.md)',''])


def agreement_result(out):
    folder=R/'agreement'
    if not (folder/'summary.json').is_file():
        return
    study=read(folder/'summary.json')
    assert study['archive']==digest(folder/'raw.npz')
    assert study['index_sha256']==digest(folder/'index.json')
    assert study['scorer_sha256']==digest(HERE/'agreement_report.py')
    assert len(study['records'])==36 and study['passing_seeds']==0
    out.extend(['### Does changing one noun change the verb?', '',
        'We asked the frozen language models to choose between “is” and “are” after phrases such as “The bird by the trees” and “The birds by the trees”. We crossed 40 subject pairs with 16 phrases. The subject changes by a single token. Both choices must be correct to count a pair. A positive shift means that switching from plural to singular increased the relative score of “is”, even if the preferred word stayed the same.', ''])
    rows=[]
    for arm in (*K,'tied_B','tied_signed'):
        cohort=[r for r in study['records'] if r['trained'] and r['arm']==arm]
        assert len(cohort)==3 and all(r['full']['n']==640 for r in cohort)
        rows.append([arm,*(pct(mean(r['full'][k] for r in cohort)) for k in
                         ('pair','congruent','conflict','direction'))])
    table(out,['Model','Complete pairs','Final noun agrees','Final noun conflicts','Positive shift'],rows)
    out.extend(['The two middle columns score individual choices. No B seed passed the required 50% complete pairs with a positive average shift for every phrase. C often moved in the right direction, but rarely chose both verbs correctly. Swapping only the subject’s hidden state affected the scores most at the input for B and C on average. A model following the first noun could solve this test without learning general grammar.', '',
                '[Plan](positive_lab/AGREEMENT.md) · [Fresh prompts and counts](positive_lab/AGREEMENT_DATA.md) · [Results and interventions at every depth](positive_lab/runs/agreement/README.md)', ''])


def lesson_result(out, short=False):
    folder=R/'lesson_eval'
    if not (folder/'summary.json').is_file():
        return
    data=read(folder/'summary.json')
    for name,sha in data['sources'].items():
        assert digest(P/name)==sha
    assert len(data['records'])==36 and not data['primary']['met']
    def cohort(arm,warm=True):
        rows=[r for r in data['records'] if r['arm']==arm and r['trained']==warm]
        assert [r['seed'] for r in rows]==list(MAIN)
        return rows
    def hits(grid,arm='B',warm=True,period='after'):
        return pct(mean(r[period][grid]['quartet'] for r in cohort(arm,warm)))
    cost=mean(r['prose']['after']-r['prose']['before'] for r in cohort('B'))
    before=mean(r['prose']['before'] for r in cohort('B'))
    after=mean(r['prose']['after'] for r in cohort('B'))
    counts=', '.join(str(r['warm']) for r in data['primary']['by_seed'])
    assert cost>.1 and all(r['after']['known']['quartet']==1 for r in cohort('B'))
    link='[Grammar lesson and controls](positive_lab/runs/lesson_eval/README.md)'
    if short:
        out.extend([f"**A separate grammar lesson exposed a limit.** B chose “is” or “are” correctly on {hits('new_places')} of four-sentence groups with familiar subjects in new places. With both nouns new to the lesson, B scored {hits('both_new')}, versus {hits('both_new','signed')} for signed. Story prediction worsened sharply. {link}",''])
        return
    out.extend(['### Can explicit lessons improve agreement?', '',
        'We used the 1,280 earlier prompts to teach the next verb in a separate copy of every model. We gave 18 pretrained models and 18 fresh controls the same 160 updates. The new exercise covered 24 other subject nouns and five other locations. Every group requires all four combinations, such as “The cat beside the boat”, “The cats beside the boat”, “The cat beside the boats” and “The cats beside the boats”. The words occurred in pretraining but were absent from the grammar lesson.', '',
        f"B solved every group in the lesson and {hits('new_places')} of groups with new locations and familiar subjects. It fell to {hits('new_subjects')} with new subjects alone. When both nouns changed, B rose from {hits('both_new',period='before')} before instruction to {hits('both_new')} afterward. Starting with random weights yielded {hits('both_new',warm=False)} after instruction. Signed reached {hits('both_new','signed')} after pretraining and instruction.",'',
        f"Familiar subjects were much easier. With only the short grammar lesson, B scored {hits('new_places',warm=False)} and signed scored {hits('new_places','signed',False)} on the new locations. Memorizing which verb goes with each first noun can explain this success.",'',
        f"The three B seeds solved {counts} groups respectively out of 120 with both nouns new to the lesson. Each fell short of the required 60. Mean fourth-stage story loss rose from {before:.3f} to {after:.3f} nats per token for B. We preserved the original language checkpoints. {link} · [Original plan](positive_lab/NUMBER_LESSONS.md) · [New words](positive_lab/NUMBER_TRANSFER_DATA.md)",''])


def residual_result(out):
    path=R/'residual_eval/summary.json'
    if not path.exists():
        return
    result=read(path)
    test=result['primary']
    assert len(result['checkpoints'])==15 and not test['met']
    ref=result['means']
    delta=next(row['mean'] for row in result['comparisons']
               if row['arm']=='small_C' and row['reference']=='linear_C')
    assert delta>0 and ref['small_C']['all_ppl']<ref['linear_C']['all_ppl']
    out.extend(['### Do smaller attention updates and division help?', '',
        f"We trained nine more fully nonnegative models and reused the linear C and signed controls. The combined change reduced fourth-lesson validation loss in {test['lower_seeds']}/3 seeds and increased mean loss by {test['mean_delta']:.5f} nats per token. It missed the planned target.", '',
        f"Reducing the attention update to one quarter on its own improved mean perplexity across all validation lessons from {ref['linear_C']['all_ppl']:.2f} to {ref['small_C']['all_ppl']:.2f}. Fourth-lesson loss still changed by {delta:+.4f} nats per token. Division alone scored {ref['divide_C']['all_ppl']:.2f} perplexity and both changes together scored {ref['both_C']['all_ppl']:.2f}. The same validation tokens gave {result['bigram']['aggregate']['all']['ppl']:.2f} for the previous-token baseline and {ref['signed']['all_ppl']:.2f} for signed. These follow-ups used previously examined validation data. [Plan](positive_lab/RESIDUAL.md) · [Full comparison](positive_lab/runs/residual_eval/README.md)",''])


def mixture_result(out):
    path=R/'mixture/scores.json'
    if not path.is_file():
        return
    data=read(path)
    group=lambda k: [r for r in data['models'] if r['model']['model']==k]
    baseline=data['bigram']['scores']['all']
    tied=group('tied_B')
    assert sorted(r['model']['seed'] for r in tied)==list(MAIN)
    assert all(r['fit']['alpha']==.4 and r['mixture']['all']['ce']<min(
        baseline['ce'],r['lm']['all']['ce']) for r in tied)
    def score(key,arm='mixture'):
        return mean(r[arm]['all']['ppl'] for r in group(key))
    out.extend(['### Does the network add information to a count model?', '',
        f"Yes, on this validation split. We calibrated each predictor and selected a mixing weight on 128,931 tokens. All three tied B runs chose 40% neural predictions and 60% bigram predictions. On the remaining {baseline['tokens']:,} validation tokens, all three mixtures beat both components in perplexity.",'',
        f"Mean perplexity was {score('tied_B','lm'):.2f} for tied B alone, {baseline['ppl']:.2f} for the calibrated bigram, {score('tied_B'):.2f} for the mixture and {score('signed'):.2f} for the signed mixture. Each mixture needs the training count table during prediction. This is a follow-up on validation data that we used earlier. [Fixed comparison](positive_lab/MIXTURE.md) · [Per-seed results](positive_lab/runs/mixture/README.md)",''])


def brief(status,runs,demos,viewer=False):
    lines=['# What a fully nonnegative network learned', '',status,'',
      '**A fully nonnegative network learned who kept what.** The nonnegative language models still trailed a simple previous-token predictor. Continue the small interpretability study and defer a billion-parameter run.', '',
      *(['**[Inspect all eight layers](LAYER_EXPLORER.html)** · Open model B offline. Switch between “bird” and “birds”, silence a unit and compare predictions before and after the grammar lesson.', ''] if viewer else []),
      *(['**[Redirect a name](NAME_EXPLORER.html)** · **[Inspect a word](WORD_EXPLORER.html)** · These two demos use the smaller word memory.', ''] if demos else []),
      '## The owner test', '',
      'A and B each passed 2/5 runs. C and the signed control passed 5/5. Combining B’s competition with C’s shared weights gave **tied B**. This fully nonnegative 41,720-parameter model passed 5/5 on the same [fixed task](positive_lab/runs/tied_primary/README.md). Median accuracy was **99.9%** on 1,000 owner swaps, requiring both answers right.', '',
      'Swapping attention between items made tied B choose the other object [99.84% of the time](positive_lab/runs/tied_mechanism/README.md), versus 26.80% for equal attention diverted elsewhere. On a [four-question check](positive_lab/runs/tied_primary/README.md), dropping “kept” took every run to zero complete stories. Restoring relative distances recovered 99.95% at the median.','']
    if (R/'scope/README.md').exists():
        data=read(R/'scope/summary.json')
        group=[r for r in data['records'] if r['arm']=='positive_sentence']
        assert len(group)==5 and all(x['swap']['all_twelve']==450 for x in group)
        lines.extend(['## Can we isolate a word?', '',
            'A specialized **9,052-parameter memory** solved [450/450 scenes](positive_lab/runs/scope/README.md) across five runs, including all twelve answers before and after name swaps. It expects the name last. Signed and unrestricted controls also solved the original scenes. [Two items per person](positive_lab/runs/action/README.md) broke this approach. A [new memory](positive_lab/runs/compose/README.md) that summed question words solved the harder task on a separate dataset.', ''])
    if (R/'init_control/README.md').exists():
        lines.extend(['Silencing [four of 48 values](positive_lab/runs/word_units/README.md) showed no repeatable selectivity. With eight values and matched dense starts, [9 of 25 nouns](positive_lab/runs/init_control/README.md) showed selective recall loss in at least four of five nonnegative runs, versus **0 of 25** for signed. The edits removed much more target signal than control edits. This suggests concentrated word codes. Dedicated concept neurons remain unproven.',''])
    steering_result(lines,short=True)
    lines.extend(['## Learning from the full corpus','',
       'Models grew from 2 to 8 layers and 590,337 to 788,481 parameters. A and C subtract a threshold. B keeps the forward pass nonnegative. Gradients can have either sign.', ''])
    results=R/'final_exam/results.json'
    qa=R/'qa_exam/test/summary.json'
    final=results.exists() and qa.exists()
    if not final:
        qa=R/'qa_exam/val/summary.json'
    rows=[]
    if qa.exists():
        stats=read(qa)
        text=read(results)['results'] if final else []
        n=stats['baseline']['metrics']['all']['n']
        lines.extend([('Held-out test across all stages. ' if final else 'Interim validation. Perplexity covers the fourth lesson. ')+
                      f'Exact match covers {n:,} questions. Lower perplexity is better. Rows average runs.', ''])
        for k in K:
            cohort=[r for r in stats['checkpoints'] if r['model']['model']==k]
            if not cohort:
                continue
            seeds={r['model']['seed'] for r in cohort}
            ppl=([r['aggregate']['all']['ppl'] for r in text if r['model']==k and r['group']=='growing64' and r['seed'] in seeds]
                 if final else [runs['growing64',k,seed,4]['validation']['layers'][-1]['ppl'] for seed in seeds])
            assert len(ppl)==len(cohort)
            rows.append([NAMES[k],len(cohort),f'{mean(ppl):.2f}',*(pct(mean(x['metrics']['all'][metric] for x in cohort)) for metric in ('exact','group_exact'))])
        table(lines,['Model','Seeds','Perplexity','Exact','Whole groups'],rows)
        base=stats['baseline']['metrics']['all']
        if final:
            testrows={x[0]:x for x in language_rows(text)}
            grouped='The 202 groups require all related answers to be right.' if n==3086 and base['groups']==202 else 'All related answers must be correct.'
            tied_sentence=f" Tied B scored {testrows['tied_B'][1]}." if 'tied_B' in testrows else ''
            lines.extend([f"The previous-token baseline scored {testrows['previous-token'][1]} perplexity on 257,515 test tokens, ahead of A, B and C.{tied_sentence} [Per-seed results](positive_lab/runs/final_exam/README.md)",''])
        else:
            grouped='Every related answer in a group must be right.'
        lines.extend([f"A baseline given the task name scored {pct(base['exact'])} by guessing its most frequent answer. {grouped} [By task](positive_lab/runs/qa_exam/{qa.parent.name}/README.md)",''])
    if all(('growing64',k,s,4) in runs for k in K for s in MAIN):
        cells=[l for k in ('A','B','C') for s in MAIN for l in runs['growing64',k,s,4]['validation']['layers']]
        lines.extend([f"**Activity.** Across A, B and C, {sum(l['units']-l['silent'] for l in cells):,} of {sum(l['units'] for l in cells):,} feedforward units exceeded 0.000001 at least once on fourth-stage validation. B can stay active by construction.",''])
    control_results(lines,short=True)
    category_probe(lines,short=True)
    lesson_result(lines,short=True)
    challenge=R/'social_exam/growing64/reserved/summary.json'
    if challenge.exists():
        cohort=read(challenge)['checkpoints']
        assert len(cohort)==12
        assert all(row['metrics'][task]['all_correct']==0 for row in cohort for task in ('statement_kind','belief_location'))
        lines.extend(['None of the 12 primary models solved a full group on the balanced [belief and deception test](positive_lab/runs/social_exam/growing64/reserved/README.md).',''])
    lines.extend(['## A sample from the corpus','',
                  '> June kept the banana. Ada kept the plum. What did June keep? **banana**', '',
                  'The 178,994 training examples contain **10,001,748 tokens**, about 40% from TinyStories and 60% from generated exercises. Only 5.29% of the targets were short answers. All 25 data hashes passed.', '',
                  '[Actual lessons](corpus_v1/PREVIEW.md) · [Design and corpus](CURRICULUM.md) · [Data audit](positive_lab/corpus_review.md) · [New challenge](corpus_v1/social_challenge/README.md)', '',
                  '**[Detailed findings](EXPERIMENT_NOTES.md)** · [Combining counts and neural predictions](positive_lab/runs/mixture/README.md) · [Reproduction guide](positive_lab/OVERNIGHT.md) · [Gemini comparison](gemini_stability/REPORT.md)','',
                  'All training ran locally. Electricity and subscription costs were not measured.',''])
    save(P/'MORNING_REPORT.md',lines)


def main():
    audit=read(P/'corpus_v1/audit.json')
    assert audit['status']=='passed' and audit['unique_prompts']==187446
    assert audit['manifest_sha256']==digest(P/'corpus_v1/data/manifest.json')
    retrieval()
    now=dt.datetime.now(ZoneInfo('Asia/Kolkata')).strftime('%d %b %Y, %I:%M %p IST')
    runs=collect()
    done=sum(t=='growing64' and s==4 for t,k,z,s in runs)
    extra_runs=collect(('tied64','hill64','residual64'))
    extra=sum(t=='tied64' and s==4 for t,k,z,s in extra_runs)
    more=sum(t!='tied64' and s==4 for t,k,z,s in extra_runs)
    aux=sum(t!='growing64' and s==4 for t,k,z,s in runs)
    total=done+aux+extra+more
    viewer=(P/'LAYER_EXPLORER.html').is_file()
    if viewer:
        from .explorer.layer_build import verify
        verify()
        parity=read(HERE/'explorer/layer_parity.json')
        assert parity['examples']==19968 and parity['choices_wrong']==0 and parity['verb_rank_differences']==5
    demos=all((P/f'{page}_EXPLORER.html').is_file() for page in ('WORD','NAME'))
    for page,check,n,wrong in (('WORD','parity', 'tests','disagreements'),
                               ('NAME','steer_parity','decisions','mismatches')):
        if not demos:
            break
        verification=read(HERE/'explorer'/f'{check}.json')
        assert verification['file_sha256']==digest(P/f'{page}_EXPLORER.html')
        assert verification[wrong]==0 and verification[n]==(7500 if page=='WORD' else 90000)
    exam=R/'final_exam/results.json'
    scored={(r['group'],r['model'],r['seed'],4) for r in read(exam)['results']
            if r['group']!='baseline'} if exam.exists() else set()
    assert scored<=set(runs)|set(extra_runs)
    if total==63 and (R/'control_audit/summary.json').is_file():
        assert scored=={key for key in (*runs,*extra_runs)
                        if key[-1]==4 and key[0] not in ('residual64','hill64')}
    out=['# Can a nonnegative network learn who kept what?', '',
         f'{now} · {total} full-corpus runs on local CPUs · {len(scored)} with test scores and {more} validation-only follow-ups · $0 in new GPU rentals','',
         '**Yes, on a narrow task.** A two-layer model with a fully nonnegative forward pass learned to retrieve the right item for a named person in all five training runs. Swapping attention between the two item positions reliably changed the answer. Removing a single word exposed a severe sensitivity to word position. General reasoning and cleanly isolated concepts remain unproven.', '',
         '**Decision.** Keep the next budget small. Show the owner swap, the attention intervention and the wording failure together. Before renting a larger cluster, require reliable transfer to unseen prompts and competitive next-token loss against the signed model.', '',
         *(['[Inside eight nonnegative layers](LAYER_EXPLORER.html) runs the actual language model B. Compare all three seeds before and after the grammar lesson. You can inspect every learned weight, read both attention heads and change a single activation. For “The bird by the trees”, silencing the largest first-layer activation at “bird” changes the final verb score difference by only about 0.0001 nats in the first pretrained model.', '',
         'All [19,968 verb choices](positive_lab/explorer/layer_parity.json) matched the saved results. Five of 39,936 individual verb ranks in the full vocabulary differed. The largest score discrepancy for either verb was below 0.000035.', ''] if viewer else []),
         *(['[Redirect a name](NAME_EXPLORER.html) · [Inspect a word](WORD_EXPLORER.html) · [How the demos work and source history](positive_lab/explorer/README.md)', '',
         'The two word-memory demos run offline. Their predictions matched the saved models in [90,000 name tests](positive_lab/explorer/steer_parity.json) and [7,500 word tests](positive_lab/explorer/parity.json). This checks implementation accuracy on the same examples.', ''] if demos else []),
         '## The corpus','',
         '**10,001,748 training tokens in 178,994 records.** Four stages introduce objects, speakers, quantities, motives and multi-step problems. A hundred nouns recur in eleven types of lessons. About 40% of the tokens come from selected TinyStories passages and 60% from programmatically written exercises. Validation contains 256,834 tokens and test contains 257,515. All 25 data hashes passed. No exact normalized prompt crossed splits.', '',
         '> June kept the banana. Ada kept the plum. What did June keep?', '>', '> **banana**', '',
         'Short answers account for just 5.29% of training targets. A color-count rule got 51/51 statement labels right on validation, and a position rule got 54/54 belief locations. Twelve plots cover all 1,059 creative writing training examples in one task. We cannot use high scores on these templates to infer understanding of lying, belief or originality.', '',
         '[Read actual lessons](corpus_v1/PREVIEW.md) · [Full curriculum](CURRICULUM.md) · [Data files](corpus_v1/data/) · [Integrity checks](corpus_v1/audit.json) · [Shortcut audit](positive_lab/corpus_review.md)', '',
         '## The controlled owner swap', '',
         'This separate test directly teaches the answer on a small, synthetic vocabulary. For example, “Nina kept the apple. Tom kept the grape. Item kept by Nina …” should produce **apple**. Swap just the names in the story and the answer must become **grape**. This is a different model and objective from predicting every token of the curriculum.', '',
         'A subtracts a firing threshold before ReLU. B uses only nonnegative values in the model forward pass, including its divisive competition. C reuses nonnegative factors for selected matrices but retains the signed threshold difference. C’s mathematical guarantee applies only to selected operators. Gradients and optimizer updates are signed throughout training.', '']
    binding(out)
    tied(out)
    varied(out)
    memory(out)
    steering_result(out)
    language(out,runs)
    control_results(out)
    category_probe(out)
    agreement_result(out)
    lesson_result(out)
    followup(out)
    extensions(out)
    if (R/'hill_eval/README.md').exists():
        hill=read(R/'hill_eval/summary.json')
        assert len(hill['checkpoints'])==24 and not hill['primary']['met']
        comparisons={(row['arm'],row['reference']):row for row in hill['comparisons']}
        a=comparisons['hill_A','A']
        assert a['lower']==3
        out.extend(['### A fully nonnegative substitute for a firing threshold', '',
            'Nine additional runs replaced threshold subtraction with a smooth gate or a linear control. These models kept the initial weights and training schedule of the corresponding A or C run. Each saw all 10,001,748 tokens. We checked forward values on two validation batches at each of 36 checkpoints.', '',
            f"The **primary test failed**. Compared with threshold C, gated C changed fourth-lesson validation loss by {hill['primary']['mean_delta']:+.4f} nats per token on average. It improved in only one seed. In a secondary comparison, gated A reduced loss by {abs(a['mean']):.3f} nats per token on average and improved in all three seeds.",'',
            f"Removing the feedforward gate entirely in C gave {hill['means']['linear_C']['all_ppl']:.2f} perplexity across all validation lessons. This was numerically better than gated C at {hill['means']['hill_C']['all_ppl']:.2f} and behind signed at {hill['means']['signed']['all_ppl']:.2f}. Attention and normalization remain nonlinear. These are validation results only. [Protocol](positive_lab/HILL.md) · [All results](positive_lab/runs/hill_eval/README.md)",''])
    if (R/'calibration/README.md').is_file():
        out.extend(['[Does adjusting the confidence of the predictions close the perplexity gap?](positive_lab/runs/calibration/README.md)',''])
    residual_result(out)
    mixture_result(out)
    replication(out)
    if total==63 and len(scored)==45:
        all_stages={**runs,**extra_runs}
        assert len(all_stages)==252
        seconds=sum(row['elapsed'] for row in all_stages.values())
        targets=sum(row['targets'] for row in all_stages.values())
        assert targets==10001748*total
        out.extend(['## Local compute', '',
           f'The 12 primary runs, 27 controls and six tied variants received test scores. We scored another 18 models on validation only. The 63 runs used {targets:,} training targets counting repetitions of the same corpus. Their 252 stage times add up to {seconds/3600:.2f} hours. Several jobs ran at once. This sum excludes the smaller retrieval tasks, separate answer continuations and evaluation.', ''])
    out.extend(['## What would justify scaling?', '',
        '1. Repeat the retrieval result on unseen lengths, more than two people and natural questions. Keep all seeds and compare signed models with the same factor tying.',
        '2. Balance the social tasks so the same words permit different answers. Test group accuracy, score original endings with people and withhold entire plots.',
        '3. For each candidate concept, predict the direction of a small intervention in advance. Measure effects on related and unrelated examples against edits matched in magnitude.',
        '4. Establish a language-quality and training-cost curve at several sizes before extrapolating to a billion parameters. The current data cannot price that run.', '',
        'All new trials used local hardware. Electricity and subscription costs were not metered. The corpus remains local. Repeated evaluations share prompts, seeds are few and the retrieval variants reuse a development benchmark. [Run guide](positive_lab/OVERNIGHT.md) · [Source of this report](positive_lab/report.py)',''])
    save(P/'EXPERIMENT_NOTES.md',out)
    brief(out[2],runs,demos,viewer)
    print(now,'complete stages',len(runs)+len(extra_runs),'full runs',total,'test scores',len(scored))


if __name__=='__main__':
    main()
