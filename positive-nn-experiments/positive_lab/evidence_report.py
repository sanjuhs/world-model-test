"""Validation-only replay of each matched answer-loss trio with the story removed or replaced."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import mean
import time
import torch
from . import answer_loss as al, evidence_check as evidence

ROOT=al.p.RUNS/'evidence_check'
MODES=('original','whole','answer')


def load(kind,seed,mode,rec,manifest,sig):
    if mode=='original':
        net,meta=al.load(kind,seed,manifest,sig)
        assert meta['checkpoint_sha256']==rec['parent_sha256']
    else:
        source=al.OUTPUT/f'{kind}_{seed}_{mode}.pt'
        assert al.fe.sha(source)==rec[mode]['sha256']
        model=torch.load(source,weights_only=True,map_location='cpu')
        assert (model['kind'],model['seed'],model['mode'])==(kind,seed,mode)
        assert model['parent_sha256']==rec['parent_sha256']
        if kind.startswith('tied_'):
            from .tied_lm import TiedLM
            net=TiedLM(kind,model['width'],model['depth'])
        else:
            net=al.p.ProgressiveLM(kind,model['width'],model['depth'])
        net.load_state_dict(model['weights'])
    return net.eval()


def compare(kind,seed,rows,prepared,manifest,sig,hashes):
    path=al.OUTPUT/f'{kind}_{seed}.json'
    rec=json.loads(path.read_text())
    out=ROOT/path.name
    key=dict(sources=hashes,comparison=al.fe.sha(path),prompts=prepared.fingerprint)
    if out.exists():
        old=json.loads(out.read_text())
        if old['key']==key:
            return old
    result=dict(kind=kind,seed=seed,key=key)
    for mode in MODES:
        net=load(kind,seed,mode,rec,manifest,sig)
        measured=evidence.measure(net,rows,prepared)
        assert measured['full']==rec[mode]['scores'], 'Replayed QA scores differ'
        result[mode]=measured
    al.p.write_json(out,result)
    return result


def report(all_rows):
    sample=all_rows[0]['original']
    n=sample['full']['all']['n']
    m=sample['shuffled_same_length']['all']['n']
    s=sample['role_swaps_same_length']['all']['n']
    text=['# Does the answer depend on the passage?', '',
          'Validation only. Original means the frozen eight-layer model. Whole and answer refer to two separate supervised continuations on the same question records. All full-prompt scores are recomputed from saved weights and checked against the training report.', '',
          f'Full and blank context compare all {n:,} questions. Matched and shuffled compare a subset of {m:,} questions. A shuffled donor comes from a different example group with the same task, lesson and token count. A blank context changes the length and may be unfamiliar. Comparing within each pair of columns controls which questions were scored.', '',
          f'The last comparison uses {s:,} directed changes within matched groups of the same length. The question stays identical, but the passage now calls for a different label. Both columns check whether the original answer was emitted. The final column checks whether every answer in each of 189 original groups was right. All values are mean percentages across the seeds listed.', '',
          '| Model | Seeds | Condition | Full | Blank | Matched | Shuffled | Before swap | Retains old answer | Whole groups |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for kind in al.KINDS:
        selected=[r for r in all_rows if r['kind']==kind]
        if not selected:
            continue
        seeds=', '.join(str(r['seed']) for r in selected)
        for mode in MODES:
            g=[r[mode] for r in selected]
            values=[mean(row[k]['all'][metric] for row in g)
                    for k in ('empty_context_change','shuffled_same_length','role_swaps_same_length')
                    for metric in ('full_exact','control_exact')]
            values.append(mean(row['full']['all']['group_exact'] for row in g))
            text.append('| '+' | '.join([kind,seeds,mode,*[f'{v:.2%}' for v in values]])+' |')
    text+=['','Shuffled text can incidentally support the same answer or make the question impossible. A wrong old answer after a swap could change to another wrong answer. Differences alone cannot establish reasoning. Templates, direct copying and punctuation can explain changes. Use whole-group scores to check whether the correct output follows each assignment.', '',
           '[Continuation study](../answer_loss/README.md) · [Passage controls](../../evidence_check.py) · [Replay code](../../evidence_report.py)','']
    tmp=ROOT/'README.pending'
    tmp.write_text('\n'.join(text))
    tmp.replace(ROOT/'README.md')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--until',type=int,default=0)
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=al.loader.DATA/'manifest.json'
        sig=al.fe.sha(path)
        manifest=json.loads(path.read_text())
        hashes=al.qa.inputs(manifest,sig,'val')['source_sha256']
        for f in [Path(evidence.__file__),Path(__file__),al.p.ROOT/'tied_lm.py']:
            hashes[f.name]=al.fe.sha(f)
        rows=list(al.qa.records('val',manifest))
        prepared=evidence.prepare(rows)
        completed={}
        while True:
            for seed in al.SEEDS:
                for kind in al.KINDS:
                    pair=kind,seed
                    if pair in completed or not (al.OUTPUT/f'{kind}_{seed}.json').exists():
                        continue
                    completed[pair]=compare(kind,seed,rows,prepared,manifest,sig,hashes)
                    report(list(completed.values()))
                    print(kind,seed,'all three models replayed',flush=True)
            if len(completed)==len(al.SEEDS)*len(al.KINDS) or time.time()>=args.until:
                break
            time.sleep(60)


if __name__=='__main__':
    main()
