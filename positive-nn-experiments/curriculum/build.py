"""Build the v1 corpus, with one training-only vocabulary and no model calls."""
from __future__ import annotations
import hashlib
import json
import random
from collections import Counter
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from . import language, pairs, skills, social, stories, objects, speakers, english, numbers

OUT = stories.BASE / 'corpus_v1'
DATA = OUT / 'data'
VOCAB = 4096
SEED = 1407
SHARES = dict(tiny=40, skills=8, language=8, social=8, paired=6, objects=12, speakers=5, english=6, numbers=7)
CREATIVE = {'object_effect','retelling','story_completion','creative_story','alternate_ending','perspective'}
MODULES = {'skills':skills, 'language':language, 'social':social,'objects':objects,'speakers':speakers,'english':english,'numbers':numbers}
BUDGETS = {'train':(1_000_000,2_000_000,3_000_000,4_000_000),
           'val':(64_000,)*4, 'test':(64_000,)*4}


def render(r):
    if not r['question']:
        return r['context'], ''
    prompt = f"{r['context']}\nQ: {r['question']}\nA:"
    suffix = ' ' + str(r['answer'])
    if suffix[-1] not in '.?!"': suffix += '.'
    return prompt, suffix


def tokenizer(pool):
    # No validation, exam or future-stage vocabulary examples.
    rng = random.Random(SEED)
    def stream():
        for _,text in pool[:4000]:
            yield text
        for module in MODULES.values():
            for _ in range(1500):
                yield ''.join(render(module.generate(rng,1,'train')))
        for _ in range(500):
            for row in pairs.make(rng,1,'train'): yield ''.join(render(row))
    tok = Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(stream(),trainer=trainers.BpeTrainer(
        vocab_size=VOCAB, min_frequency=2, show_progress=False,
        special_tokens=['<pad>','<unk>','<bos>','<eos>'],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    assert tok.get_vocab_size()==VOCAB and tok.token_to_id('<eos>')==3
    return tok


def generate_group(source, rng, lesson, split, pool):
    if source=='tiny': return [stories.passage(pool,lesson)]
    if source=='paired': return pairs.make(rng,lesson,split)
    if source=='social' and lesson==4 and rng.random()<0.20:
        return social.contrast_set(rng,split)
    return [MODULES[source].generate(rng,lesson,split)]


def serialize(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'))


def build_part(dest, tok, seen, pool, split, stage, budget):
    rng = random.Random(f'{SEED}/{split}/{stage}')
    rows, rejects = [], Counter()
    for source, share in SHARES.items():
        # Draw fresh examples of earlier skills so replay needn't duplicate strings.
        lesson_mix = [(stage,1)] if stage==1 or split!='train' else [(stage,.75),(0,.25)]
        for level, part in lesson_mix:
            goal = round(budget * share * part / 100)
            n, tries = 0, 0
            while n < goal:
                tries += 1
                if tries > max(500, goal//3):
                    raise RuntimeError(f'Not enough variety for {source} {stage} {level} {split} ({n}/{goal})')
                lesson = level or rng.randrange(1,stage)
                group = generate_group(source,rng,lesson,split,pool)
                keys = [stories.fingerprint(r['context']+' '+r['question']) for r in group]
                if len(set(keys))!=len(group) or any(k in seen for k in keys):
                    rejects['duplicate']+=1
                    continue
                cooked = []
                for r,key in zip(group,keys):
                    prompt,suffix = render(r)
                    text = prompt+suffix
                    if stories.RESERVED.search(text) or '<|' in text or '<eos>' in text:
                        break
                    ids = tok.encode(text).ids + [3]
                    # Keep a complete QA example together. Full natural stories
                    # may span windows in a streaming LM. Never truncate an answer.
                    if len(ids) > (128 if suffix else 256):
                        break
                    assert 1 not in ids and tok.decode(ids[:-1])==text
                    mode = 'lm' if not suffix else ('writing' if r['task'] in CREATIVE else 'qa')
                    cooked.append((dict(r,id=key,source=source,lesson=lesson,mode=mode,
                                        split=split,stage=stage,text=text,tokens=len(ids)),ids))
                if len(cooked)!=len(group):
                    rejects['reserved_or_length']+=1
                    continue
                if len(group)>1:
                    group_id=hashlib.sha256(''.join(keys).encode()).hexdigest()[:16]
                    for r,_ in cooked: r['group']=group_id
                rows.extend(cooked)
                seen.update(keys)
                n+=sum(len(ids) for _,ids in cooked)
    rng.shuffle(rows)
    stem = dest/f'{split}_{stage}'
    by_source, by_task, by_level = Counter(), Counter(), Counter()
    by_mode = Counter()
    offset = 0
    with stem.with_suffix('.jsonl').open('w',encoding='utf-8') as data, stem.with_suffix('.bin').open('wb') as out:
        for r,ids in rows:
            r['offset']=offset
            data.write(serialize(r)+'\n')
            out.write(np.asarray(ids,dtype='<u2').tobytes())
            offset+=len(ids)
            by_source[r['source']]+=len(ids)
            by_level[r['lesson']]+=len(ids)
            by_task[r['task']]+=1
            by_mode[r['mode']]+=1
    assert budget<=offset<=budget+4000
    print(stem.name,len(rows),'examples',offset,'tokens',dict(rejects),flush=True)
    return dict(tokens=offset,examples=len(rows),task_counts=by_task,mode_counts=by_mode,
                source_tokens=by_source,lesson_tokens=by_level,discarded_groups=rejects)


def main():
    dest = OUT/'building'
    dest.mkdir(exist_ok=True,parents=True)
    pools = stories.collect()
    print('Filtered source pool sizes', {k:len(v) for k,v in pools.items()},flush=True)
    tok=tokenizer(pools['train'])
    tok.save(str(dest/'tokenizer.json'))
    seen=set()
    info = dict(version=1,seed=SEED,source_sha256=stories.HASHES,
                vocabulary=VOCAB,end_of_text=3,format='little-endian uint16',
                train_source_percent=SHARES,parts={})
    for split, budgets in BUDGETS.items():
        for stage,budget in enumerate(budgets,1):
            info['parts'][f'{split}_{stage}']=build_part(dest,tok,seen,pools[split],split,stage,budget)
    info['totals']={s: {k:sum(x[k] for name,x in info['parts'].items() if name.startswith(s+'_'))
                        for k in ('examples','tokens')} for s in BUDGETS}
    info['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(dest.glob('*')) if p.suffix in ('.jsonl','.bin') or p.name=='tokenizer.json'}
    (dest/'manifest.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')
    DATA.mkdir(exist_ok=True)
    for p in dest.iterdir(): p.replace(DATA/p.name)
    dest.rmdir()
    print(info['totals'],flush=True)

if __name__=='__main__':
    main()
