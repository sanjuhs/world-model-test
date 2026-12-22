"""Supplementary prompt and answer loss accounting. No effect on gating."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer
import torch

from . import phase05_score as s


@lru_cache(None)
def batches():
    s.health._inputs()
    s.validate_v2()
    tok = Tokenizer.from_file(str(s.p.DATA/'tokenizer.json'))
    parts = defaultdict(list)
    for name, root in [('v1', s.p.DATA), ('v2', s.V2)]:
        for i in range(1,5):
            ids = np.memmap(root/f'val_{i}.bin', dtype='<u2', mode='r')
            with (root/f'val_{i}.jsonl').open() as f:
                for r in map(json.loads,f):
                    if r['mode'] not in ('qa','writing'):
                        continue
                    text = r['text']
                    prefix, sep, answer = text.rpartition('\nA:')
                    if r['split'] != 'val' or not sep or not prefix or not answer:
                        raise ValueError('Malformed answer')
                    prompt = tok.encode(prefix+sep).ids
                    start = r['offset']
                    target = ids[start:start+r['tokens']]
                    if (target.tolist() != tok.encode(text).ids+[s.loader.EOS]
                            or target[:len(prompt)].tolist() != prompt or len(prompt)>=len(target)-1):
                        raise ValueError('Tokenization crosses answer boundary')
                    (x,y), = s.loader.windows(target, r['mode'], 128)
                    parts[name, len(x)//8].append((x,y,len(prompt)))
    out = []
    for (name,_),bucket in parts.items():
        for i in range(0,len(bucket),24):
            subset = bucket[i:i+24]
            x,y = s.loader._pad([(x,y) for x,y,_ in subset])
            valid = y != s.loader.IGNORE
            prompt = np.arange(y.shape[1])[None,:] < np.array([k for _,_,k in subset])[:,None]
            out.append((name,torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(prompt[valid])))
    return out


@torch.inference_mode()
def measure(cell):
    row = json.loads(s.path(cell).read_text())
    s.validate(row,cell)
    net,_ = s.load(cell)
    sums = defaultdict(lambda: [0.,0,0])
    for name,x,y,mask in batches():
        gold,loss,hits = s.predict(net,x,y)
        s.add(sums[name,'prompt'], loss[mask], hits[mask])
        s.add(sums[name,'answer'], loss[~mask], hits[~mask])
        mask_text = (~mask) & (gold != s.loader.EOS)
        s.add(sums[name,'text'], loss[mask_text], hits[mask_text])
    result = {}
    for name,nprompt,nanswer,nrows in [('v1',138304,15957,3246), ('v2',41884,2803,636)]:
        a = {part:s.divide(sums[name,part]) for part in ('prompt','answer','text')}
        if [v['tokens'] for v in a.values()] != [nprompt,nanswer,nanswer-nrows]:
            raise ValueError('Incomplete exercise partitions')
        groups = ([row['v1']['exercises']] if name=='v1' else
                  [row['v2']['language'][k] for k in ('social','comprehension')])
        total = sum(v['ce']*v['tokens'] for v in groups)
        total2 = sum(sums[name,part][0] for part in ('prompt','answer'))
        if (sum(v['tokens'] for v in groups) != nprompt+nanswer
                or abs(total-total2)/(nprompt+nanswer)>1e-5):
            raise ValueError('Inconsistent loss accounting')
        result[name]=a
    return dict(kind=cell[0],seed=cell[1],bias=cell[2],smoothing=cell[3],sha256=row['sha256'],
                source=s.base.digest(Path(__file__)),scores=result)


def run(follow):
    out = s.ROOT/'answers'
    out.mkdir(exist_ok=True,parents=True)
    todo = list(s.cells())
    while todo:
        for cell in list(todo):
            if not s.path(cell).exists():
                continue
            path=out/s.path(cell).name
            r=json.loads(path.read_text()) if path.is_file() else {}
            if (r.get('sha256') != s.base.digest(s.checkpoint(cell)) or
                    r.get('source') != s.base.digest(Path(__file__))):
                r=measure(cell)
                s.p.write_json(path,r)
            print(path.stem, *(round(r['scores']['v1'][k]['ce'],4) for k in ('prompt','answer','text')),
                  flush=True)
            todo.remove(cell)
        if not follow or not todo:
            break
        time.sleep(10)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--follow',action='store_true')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(cli.parse_args().follow)
