"""Explore one fitted interpolation weight per calibrated LM on validation only."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from . import calibration as cal
from . import final_exam as fe
from . import progression as p

OUT = p.RUNS / 'mixture'
PRIOR = p.RUNS / 'calibration' / 'scores.json'
PRIOR_HASH = '7d481801d1a77cc7717c3053425410cfdc240e60987403916c425f11b8e638d7'
ARMS = ('tied_B', 'signed', 'A', 'B', 'C', 'tied_signed')
GRID = tuple(i / 20 for i in range(21))
MODES = ('all', 'prose', 'exercises')
TOL = 1e-6


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def key(obj):
    return cal.sha(json.dumps(obj, sort_keys=True, allow_nan=False))


def sources():
    """Verify previous choices and reconstructed validation windows without inference."""
    require(fe.sha(PRIOR) == PRIOR_HASH, 'Calibration results changed')
    prior = json.loads(PRIOR.read_text())
    manifest_path = p.DATA/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    old = cal.inputs(manifest,fe.sha(manifest_path))
    old['split'], halves = cal.validation(manifest)
    require(key(old) == key(prior['inputs']), 'Corpus, calibration code, runtime or split changed')
    refs = {}
    for record in prior['results']:
        meta = record['model']
        arm, seed = meta['model'], meta.get('seed')
        if seed is not None:
            folder = p.RUNS/meta['group']
            cp = folder/f'{arm}_{seed}_s4.pt'
            require(fe.sha(cp)==meta['checkpoint_sha256'], f'Changed weights for {cp.name}')
            for name, digest in meta['stage_sha256'].items():
                require(fe.sha(folder/name)==digest, f'Changed metadata for {name}')
        refs[arm,seed] = record
    ids = {(a,s) for a in ARMS for s in fe.SEEDS} | {('bigram',None)}
    require(len(prior['results'])==len(ids) and set(refs)==ids, 'Expected 18 LMs and one bigram')
    context = dict(prior_sha256=PRIOR_HASH, protocol_sha256=fe.sha(p.ROOT/'MIXTURE.md'),
                   evaluator_sha256=fe.sha(Path(__file__)), calibration=prior['inputs'], grid=list(GRID))
    return context, manifest, halves, refs


def bigram_table(counts, temperature):
    """One vocabulary-by-vocabulary table. Never retain per-position output distributions."""
    vocab = len(counts.uni)
    table = torch.empty((vocab,vocab),dtype=torch.float64)
    for i in range(0,vocab,cal.CHUNK):
        ids = torch.arange(i,min(vocab,i+cal.CHUNK))
        logits = cal.bigram_logits(counts,ids)
        table[i:i+len(ids)] = (logits/temperature).softmax(1)
    require(bool((table>0).all()) and torch.equal(table.argmax(1),torch.from_numpy(counts.best)),
            'Invalid calibrated bigram')
    return table


def positions(batches, table):
    """Store a single observed-token probability and a hit indicator per position."""
    previous, targets, modes = [], [], []
    for x,y,lm in batches:
        mask = y!=cal.loader.IGNORE
        previous.append(x[mask])
        targets.append(y[mask])
        modes.append(lm)
    prev, gold, prose = map(torch.cat,(previous,targets,modes))
    return dict(previous=prev, gold=gold, prose=prose,
                logp=table[prev,gold].log().numpy(), hits=table.argmax(1)[prev].eq(gold).numpy())


def interpolate(bigram, lm, alpha):
    """Log of the arithmetic probability mixture, with exact pure endpoints."""
    if alpha==0:
        return bigram
    if alpha==1:
        return lm
    return np.logaddexp(bigram+math.log1p(-alpha),lm+math.log(alpha))


def select(bigram, lm):
    losses = ([float(-bigram.mean())]*len(GRID) if np.array_equal(bigram,lm)
              else [float(-interpolate(bigram,lm,a).mean()) for a in GRID])
    require(all(map(math.isfinite,losses)), 'Nonfinite fitting loss')
    return dict(alpha=GRID[losses.index(min(losses))], ce=losses, tokens=len(lm))


def top_choice(table, previous, logp, alpha):
    if alpha==1:
        return logp.argmax(1)
    # Advanced indexing copies only this chunk of conditional probabilities.
    mix = table[previous]
    if alpha:
        mix.mul_(1-alpha).add_(logp.double().exp(),alpha=alpha)
    return mix.argmax(1)


def metrics(logp, hits, prose):
    result = {}
    for mode, mask in (('all',np.ones_like(prose)),('prose',prose),('exercises',~prose)):
        tokens = int(mask.sum())
        require(tokens>0, 'Missing scoring domain')
        correct = int(hits[mask].sum())
        ce = float(-logp[mask].mean())
        result[mode] = dict(tokens=tokens,ce=ce,ppl=math.exp(ce),correct=correct,accuracy=correct/tokens)
    return result


def predict(net, batches, pos, temperature, *, table=None, alpha=None):
    """Run once per half. The fit pass needs only the LM probability of each target."""
    n = len(pos['gold'])
    observed = np.empty(n,dtype=np.float64)
    if alpha is not None:
        hits, combined = np.empty(n,dtype=bool), np.empty(n,dtype=bool)
    i = 0
    for logits, gold, prose in cal.stream(batches,net=net):
        sl = slice(i,i+len(gold))
        require(torch.equal(gold,pos['gold'][sl]) and torch.equal(prose,pos['prose'][sl]),
                'Calibration window order changed')
        maximum, top = logits.max(1)
        logp = ((logits-maximum[:,None])/temperature).log_softmax(1)
        observed[sl] = logp.gather(1,gold[:,None]).squeeze(1).numpy()
        if alpha is not None:
            hits[sl] = top.eq(gold).numpy()
            combined[sl] = top_choice(table,pos['previous'][sl],logp,alpha).eq(gold).numpy()
        i += len(gold)
    require(i==n and np.isfinite(observed).all(), 'Incomplete LM scores')
    if alpha is None:
        return observed
    mask = pos['prose'].numpy()
    mixed = interpolate(pos['logp'], observed, alpha)
    return metrics(observed,hits,mask), metrics(mixed,combined,mask)


@torch.inference_mode()
def measure(net, halves, pos, table, ref):
    net.eval()
    before = {k:x.clone() for k,x in net.state_dict().items()}
    temperature = ref['fit']['selected']
    lm = predict(net,halves['fit'],pos['fit'],temperature)
    fitted = select(pos['fit']['logp'],lm)
    pure, mixed = predict(net,halves['score'],pos['score'],temperature,table=table,alpha=fitted['alpha'])
    require(all(torch.equal(v,before[k]) for k,v in net.state_dict().items()),'Frozen checkpoint mutated')
    return dict(model=ref['model'],temperature=temperature,fit=fitted,lm=pure,mixture=mixed)


def check_component(temperature, fit_ce, scored, ref):
    require(temperature==ref['fit']['selected'],'Wrong frozen temperature')
    require(abs(fit_ce-ref['fit']['ce'][str(temperature)])<=TOL,'Fitting control mismatch')
    for k in MODES:
        old = ref['calibrated'][k]
        require(abs(scored[k]['ce']-old['ce'])<=TOL and scored[k]['correct']==old['correct']
                and scored[k]['tokens']==old['tokens'], f'{k} control mismatch')


def check_metrics(scores, split):
    for k in MODES:
        r = scores[k]
        require(r['tokens']==split['tokens' if k=='all' else k], 'Wrong held-out denominator')
        require(0<=r['correct']<=r['tokens'] and r['accuracy']==r['correct']/r['tokens'],
                'Invalid top-1 counts')
        require(math.isfinite(r['ce']) and r['ce']>=0 and math.isclose(math.exp(r['ce']),r['ppl']),
                'Invalid PPL')
    require(sum(scores[k]['correct'] for k in MODES[1:])==scores['all']['correct'],'Hit total mismatch')
    nll = sum(scores[k]['ce']*scores[k]['tokens'] for k in MODES[1:])
    require(math.isclose(nll,scores['all']['ce']*scores['all']['tokens']),'Loss pooling mismatch')


def check_pair(result, bigram, ref, split):
    fit = result['fit']
    losses = fit['ce']
    require(result['model']==ref['model'], 'Checkpoint identity mismatch')
    require(fit['tokens']==split['fit']['tokens'] and len(losses)==len(GRID)
            and all(map(math.isfinite,losses)), 'Fitting grid mismatch')
    require(fit['alpha']==GRID[losses.index(min(losses))],'Alpha was not the fit minimizer')
    require(math.isclose(losses[0],bigram['fit_ce']),'Bigram grid endpoint mismatch')
    check_component(result['temperature'], losses[-1], result['lm'], ref)
    for k in ('lm','mixture'):
        check_metrics(result[k],split['score'])
    for k in MODES:
        # Jensen's inequality is a useful sanity check on arithmetic interpolation.
        a = fit['alpha']
        bound = (1-a)*bigram['scores'][k]['ce'] + a*result['lm'][k]['ce']
        require(result['mixture'][k]['ce'] <= bound+1e-9, 'Invalid mixture likelihood')
    if fit['alpha'] in (0,1):
        require(result['mixture']==(result['lm'] if fit['alpha'] else bigram['scores']),
                'Pure endpoint changed its score')


def compare(big, rows):
    comparisons = {}
    for arm in ARMS:
        group = [r for r in rows if r['model']['model']==arm]
        require([r['model']['seed'] for r in group]==list(fe.SEEDS), 'Missing or unordered seed')
        comparisons[arm] = {}
        for mode in MODES:
            diff = {str(r['model']['seed']):r['mixture'][mode]['ce']-big['scores'][mode]['ce'] for r in group}
            vs_lm = {str(r['model']['seed']):r['mixture'][mode]['ce']-r['lm'][mode]['ce'] for r in group}
            comparisons[arm][mode] = dict(
                vs_bigram=diff, vs_lm=vs_lm, mean_vs_bigram=mean(diff.values()), mean_vs_lm=mean(vs_lm.values()),
                lower=sum(v<0 for v in diff.values()),equal=sum(v==0 for v in diff.values()),
                higher=sum(v>0 for v in diff.values()),
                beats_both=sum(diff[k]<0 and vs_lm[k]<0 for k in diff))
    return comparisons


def markdown(report):
    big, rows, changes = report['bigram'], report['models'], report['changes']
    main = changes['tied_B']['all']
    lines = ['# Does the language model add information to a bigram?', '',
             f"The tied_B mixture improved scoring loss over the calibrated bigram on **{main['lower']}/3 seeds**. "
             f"The mean change was **{main['mean_vs_bigram']:+.5f} nats per token**. "
             f"It beat both components on {main['beats_both']}/3 seeds.", '',
             'This is a separate predictor that requires stored training counts during inference. '
             'The frozen language models themselves are unchanged. The result concerns next-token prediction '
             'on reused validation data and cannot establish reasoning ability.', '',
             '## Paired change in cross-entropy', '',
             'Each seed column subtracts calibrated bigram loss from mixture loss on identical tokens. '
             'Negative values favor mixing. The last column compares with the calibrated LM alone. '
             'The tied_B comparison was primary and the other rows are secondary controls.', '',
             '| LM | 101 | 202 | 303 | Mean | Lower / equal / higher | Mean vs LM |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        d = changes[arm]['all']
        values = ' | '.join(f"{d['vs_bigram'][str(s)]:+.5f}" for s in fe.SEEDS)
        lines.append(f"| {arm} | {values} | {d['mean_vs_bigram']:+.5f} | "
                     f"{d['lower']} / {d['equal']} / {d['higher']} | {d['mean_vs_lm']:+.5f} |")
    lines += ['', '## Overall and domain scores', '',
              'Each row uses the same mixture weight for all domains. Each cell gives cross-entropy in nats '
              'per token, perplexity, and top-1 accuracy, in that order. Lower loss and perplexity are better. '
              'The LM-only row uses the same frozen temperature as its mixture. α is the probability weight assigned to the LM.', '',
              '| Predictor | Seed | LM temperature | α | Overall CE / PPL / top 1 | Prose CE / PPL / top 1 | Exercise CE / PPL / top 1 |',
              '|---|---:|---:|---:|---:|---:|---:|']

    def line(model, seed, temp, alpha, scores):
        vals = [model,str(seed),str(temp),f'{alpha:.2f}']
        vals.extend(f"{scores[k]['ce']:.4f} / {scores[k]['ppl']:.2f} / {scores[k]['accuracy']:.2%}" for k in MODES)
        return '| '+' | '.join(vals)+' |'

    lines.append(line('Bigram only','—','—',0.,big['scores']))
    for r in rows:
        meta = r['model']
        for suffix, a, name in [(' alone',1.,'lm'),(' + bigram',r['fit']['alpha'],'mixture')]:
            lines.append(line(meta['model']+suffix,meta['seed'],r['temperature'],a,r[name]))
    split = report['inputs']['calibration']['split']
    fit, score = split['fit'], split['score']
    lines += ['', '## Selection and checks', '',
              f"The previous calibration split provided {fit['records']:,} fitting records ({fit['tokens']:,} tokens) "
              f"and {score['records']:,} scoring records ({score['tokens']:,} tokens, including {score['prose']:,} "
              f"in prose and {score['exercises']:,} in exercises). Exercises include prompts and answers.",
              '', f"The calibrated bigram temperature was {big['temperature']}. With both temperatures fixed, "
              'the fit calculation selected one arithmetic interpolation weight from 0 through 1 in steps of 0.05. '
              'It minimized pooled fitting loss, breaking ties toward the bigram. The scoring half was used only after selection.',
              '', 'Pure component losses reproduce the calibration controls within 0.000001 nats per token, '
              'with identical scoring top-1 counts. Every checkpoint passed the frozen-state check. '
              'There is no independent test claim or significance claim.', '',
              '[Protocol](../../MIXTURE.md) · [Scores and fitting curves](scores.json) · [Previous calibration](../calibration/README.md)', '']
    return '\n'.join(lines)


def verify(report, context, refs):
    require(report['inputs']==context, 'Provenance mismatch')
    big, rows = report['bigram'], report['models']
    check_component(big['temperature'],big['fit_ce'],big['scores'],refs['bigram',None])
    check_metrics(big['scores'],context['calibration']['split']['score'])
    require(len(rows)==len(refs)-1, 'Incomplete scores')
    for row in rows:
        meta = row['model']
        check_pair(row,big,refs[meta['model'],meta['seed']],context['calibration']['split'])
    require(report['changes']==compare(big,rows), 'Summary mismatch')


def run(context, manifest, halves, refs):
    models = { (m['model'],m['seed']):(net,m) for net,m in
              fe.unlock(manifest,context['calibration']['manifest_sha256'],[p.RUNS/'tied64']) }
    require(set(models)==set(refs)-{('bigram',None)}, 'Different cohort than calibration')
    ref_b = refs['bigram',None]
    temp = ref_b['fit']['selected']
    table = bigram_table(cal.frequencies(manifest),temp)
    pos = {k:positions(v,table) for k,v in halves.items()}
    xs = pos['score']
    big = dict(temperature=temp,fit_ce=float(-pos['fit']['logp'].mean()),
               scores=metrics(xs['logp'],xs['hits'],xs['prose'].numpy()))
    check_component(temp,big['fit_ce'],big['scores'],ref_b)
    rows = []
    for arm in ARMS:
        for seed in fe.SEEDS:
            net, meta = models[arm,seed]
            ref = refs[arm,seed]
            require(meta==ref['model'], 'Checkpoint metadata mismatch')
            cache = OUT/f'{arm}_{seed}.json'
            stamp = key([context,meta])
            if cache.exists():
                cached = json.loads(cache.read_text())
                require(cached['key']==stamp,'Stale cache')
                row = cached['model_result']
            else:
                row = measure(net,halves,pos,table,ref)
                check_pair(row,big,ref,context['calibration']['split'])
                p.write_json(cache,dict(key=stamp,model_result=row))
            rows.append(row)
            print(arm, seed, 'alpha',row['fit']['alpha'], 'CE',row['mixture']['all']['ce'],flush=True)
    report = dict(inputs=context,bigram=big,models=rows,changes=compare(big,rows))
    verify(report,context,refs)
    p.write_json(OUT/'scores.json',report)
    tmp = OUT/'README.pending'
    tmp.write_text(markdown(report),encoding='utf8')
    tmp.replace(OUT/'README.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--run',action='store_true')
    options.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    context, manifest, halves, refs = sources()
    if args.run:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'run.log').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            start = time.monotonic()
            print(f'PID {os.getpid()} started {time.ctime()}',file=lock,flush=True)
            run(context,manifest,halves,refs)
            print(f'Completed {time.ctime()} in {time.monotonic()-start:.1f} s',file=lock)
    report = json.loads((OUT/'scores.json').read_text())
    verify(report,context,refs)
    require(markdown(report)==(OUT/'README.md').read_text(),'Markdown differs from saved metrics')
    print('Verified all models, endpoints, counts, alpha choices and report.')


if __name__=='__main__':
    main()
