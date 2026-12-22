"""Two alternative objectives, each with the exact Phase 1 LM denominator."""
import torch
from torch.nn import functional as F

ANSWER=10.
CONTRAST=30.


def distractor_nll(net,x,qa):
    """One causal pass over all wrong completions. Sum per sequence through EOS."""
    seq=[(i,p,b) for i,p,_,neg in qa for b in neg]
    width=max(p+len(b) for _,p,b in seq)
    if width>net.length:
        raise ValueError('Would truncate negative')
    z=x.new_zeros(len(seq),width)
    target=x.new_full(z.shape,-100)
    for j,(i,p,b) in enumerate(seq):
        # x begins with BOS, so x[p] is the last token of the prompt.
        z[j,:p+1]=x[i,:p+1]
        suffix=x.new_tensor(b)
        z[j,p+1:p+len(b)]=suffix[:-1]
        target[j,p:p+len(b)]=suffix
    valid=target!=-100
    logits=net.logits(net.encode(z)[0][-1][valid])
    losses=F.cross_entropy(logits,target[valid],reduction='none')
    return losses.new_zeros(target.shape).masked_scatter(valid,losses).sum(1)


def ranking(gold,wrong,qa):
    # Negative tails occupy contiguous rows in the same order as qa.
    groups={1:[],3:[]}
    cursor=0
    for i,(_,_,_,negs) in enumerate(qa):
        n=len(negs)
        groups[n].append((i,cursor))
        cursor+=n
    if cursor!=wrong.numel() or gold.numel()!=len(qa):
        raise ValueError('Candidate count')
    total=gold.new_zeros(())
    for n,group in groups.items():
        if group:
            rows,offsets=zip(*group)
            columns=torch.tensor(offsets)[:,None]+torch.arange(n)[None,:]
            # First column is the true answer. Subtract its score for stability.
            margins=gold[list(rows),None]-wrong[columns]
            total=total+torch.logsumexp(F.pad(margins,(1,0)),dim=1).sum()
    return total


def objective(net,x,y,qa,arm):
    valid=y!=-100
    logits=net.logits(net.encode(x)[0][-1][valid])
    gold=y[valid]
    if not qa:
        base=F.cross_entropy(logits,gold)
        return base,base.detach(),0.
    losses=F.cross_entropy(logits,gold,reduction='none')
    base=losses.mean()
    mask=torch.zeros_like(valid)
    for i,p,suffix,_ in qa:
        mask[i,p:p+len(suffix)]=True
    matrix=losses.new_zeros(y.shape).masked_scatter(valid,losses)
    if arm=='answer':
        extra=(ANSWER-1.)*matrix[mask].sum()
    elif arm=='contrast':
        true=(matrix*mask).sum(1)[[i for i,_,_,_ in qa]]
        extra=CONTRAST*ranking(true,distractor_nll(net,x,qa),qa)
    else:
        raise ValueError(arm)
    return base+extra/gold.numel(),base.detach(),extra.detach().item()
