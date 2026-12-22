"""Replay prior v1-trained references on the same changed v2 families."""
import json
import torch

from . import phase1_score as score, phase1_train as t

OUT=t.ROOT/'reference.json'


def collect():
    out=[]
    for seed in t.SEEDS:
        for kind in score.prior.A:
            cell=kind,seed,'log1p_init',0.
            reference=json.loads(score.prior.path(cell).read_text())
            score.prior.validate(reference,cell)
            net,rec=t.base.load(kind,seed)
            result=score.questions(net)
            if result['qa']!=reference['v2']['qa']:
                raise ValueError('Changed baseline')
            out.append(dict(kind=kind,seed=seed,sha256=rec['sha256'],
                            prior_sha256=t.digest(score.prior.path(cell)),
                            whole=result['qa']['all']['whole_exact_hits'],
                            exact=result['qa']['all']['exact_hits'],
                            v1_pairs=reference['passage']['assignments']['both_correct'],
                            **{k:result[k] for k in ('swaps','answer_ce','exact_families')}))
    t.p.write_json(OUT,dict(rows=out,sources=score.signature()))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    collect()
