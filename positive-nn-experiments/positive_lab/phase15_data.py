"""Join the exact Phase 1 batches to answers. Only the contrastive arm uses families."""
from collections import defaultdict
from dataclasses import dataclass
import json
import random

import numpy as np
from tokenizers import Tokenizer
import torch

from curriculum import loader
from . import phase1_train as t


@dataclass(frozen=True)
class Answer:
    prompt: int
    suffix: tuple
    family: tuple | None = None


def metadata(contrast):
    tok=Tokenizer.from_file(str(t.DATA/'tokenizer.json'))
    ids=np.memmap(t.DATA/'train_1.bin',dtype='<u2',mode='r')
    bins=defaultdict(list)
    families=defaultdict(list)
    cursor=0
    with (t.DATA/'train_1.jsonl').open() as f:
        for r in map(json.loads,f):
            if (r['split'],r['stage'],r['offset'])!=('train',1,cursor):
                raise ValueError('Wrong partition or offset')
            n=r['tokens']
            if r['mode']=='qa':
                prefix=tok.encode(r['prompt']).ids
                suffix=tuple(tok.encode(r['answer']).ids+[loader.EOS])
                if (n>128 or not r['prompt'].endswith('\nA:') or
                        prefix+list(suffix)!=ids[cursor:cursor+n].tolist()):
                    raise ValueError('Answer alignment error')
                key=None
                if contrast:
                    key=(r['source'],r['family'])
                    families[key].append(suffix)
                bins[(n-1)//8].append(Answer(len(prefix),suffix,key))
            else:
                for x,_ in loader.windows(ids[cursor:cursor+n],r['mode'],128):
                    bins[(len(x)-1)//8].append(None)
            cursor+=n
    if cursor!=t.TARGETS:
        raise ValueError('Incomplete training index')
    if contrast and (len(families)!=16648 or
            any(len(v) not in (2,4) or len(v)!=len(set(v)) for v in families.values())):
        raise ValueError('Incomplete training family')
    chunks=[v[i:i+24] for v in bins.values() for i in range(0,len(v),24)]
    random.Random(147).shuffle(chunks)
    return chunks,families


def data(contrast):
    rows=t.data()   # verifies the hashes of x and y, including padding and overlaps
    chunks,families=metadata(contrast)
    stats=dict(questions=0,suffix=0,negative_sequences=0,extra_positions=0,negative_suffix=0)
    result=[]
    for (x,y,lm),items in zip(rows,chunks,strict=True):
        if len(items)!=len(x):
            raise ValueError('Batch length changed')
        size=(y.numpy()!=loader.IGNORE).sum(axis=1)
        if not np.array_equal(np.repeat([a is None for a in items],size),lm.numpy()):
            raise ValueError('Misaligned LM and QA rows')
        qa=[]
        for i,a in enumerate(items):
            if a is None:
                continue
            if size[i]!=a.prompt+len(a.suffix) or tuple(y[i,a.prompt:size[i]].tolist())!=a.suffix:
                raise ValueError('Misaligned answer')
            neg=tuple(b for b in families[a.family] if b!=a.suffix) if contrast else ()
            stats['questions']+=1
            stats['suffix']+=len(a.suffix)
            for b in neg:
                if a.prompt+len(b)>128:
                    raise ValueError('Answer exceeds context')
                stats['negative_sequences']+=1
                stats['extra_positions']+=a.prompt+len(b)
                stats['negative_suffix']+=len(b)
            qa.append((i,a.prompt,a.suffix,neg))
        result.append((x,y,qa))
    if (stats['questions'],stats['suffix'],stats['negative_sequences'])!=(33698,124350,35306 if contrast else 0):
        raise ValueError('Incomplete supervision')
    return result,stats
