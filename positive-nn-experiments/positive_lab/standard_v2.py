"""One conventional Transformer reference on the shuffled v1 curriculum.

Use --check for synthetic tests or --run --threads 2 for the isolated study.
All generated files live under runs/phase2/standard. Validation only.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from curriculum import loader
from . import controls, final_exam as fe, progression as p

OUT = p.RUNS/"phase2"/"standard"
SCHEDULE = p.RUNS/"mixed64"/"schedule.json"
INDEX = "63dc7fb428595d3262dae5f851fff71a25ba92942d0d5081639a84efff09f78c"
SEED, WIDTH, HEADS, FF, CONTEXT = 101,64,2,128,128
STAGES = (1,2,3,4)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def init(module):
    if isinstance(module,(nn.Linear,nn.Embedding)):
        nn.init.normal_(module.weight,mean=0.,std=.02)
        if isinstance(module,nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)


class Block(nn.Module):
    """Pre-LayerNorm residual block. Both heads include the current position."""
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH,3*WIDTH)
        self.project = nn.Linear(WIDTH,WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.up = nn.Linear(WIDTH,FF)
        self.down = nn.Linear(FF,WIDTH)
        self.apply(init)
        # Use one fixed initialization scale based on the final eight layers.
        for linear in (self.project,self.down):
            nn.init.normal_(linear.weight,std=.02/math.sqrt(2*8))

    def attention(self,x):
        batch,tokens,_ = x.shape
        q,k,v = self.qkv(self.norm1(x)).view(batch,tokens,3,HEADS,WIDTH//HEADS).permute(2,0,3,1,4)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        return self.project(y.transpose(1,2).reshape(batch,tokens,WIDTH))

    def forward(self,x):
        x = x + self.attention(x)
        h = F.gelu(self.up(self.norm2(x)))
        return x + self.down(h),h


class StandardLM(nn.Module):
    def __init__(self,kind="standard",dim=WIDTH,layers=2):
        super().__init__()
        require(kind=="standard" and dim==WIDTH and layers in (2,4,6,8),"Invalid standard model")
        self.kind,self.dim = kind,dim
        # All persistent parameters precede the layer list. Appending two layers
        # therefore preserves the parameter order of every saved optimizer group.
        self.embedding = nn.Embedding(p.VOCAB,WIDTH)
        self.position = nn.Embedding(CONTEXT,WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.output = nn.Linear(WIDTH,p.VOCAB,bias=False)
        self.apply(init)
        self.layers = nn.ModuleList(Block() for _ in range(layers))
        self.register_buffer("gain",torch.ones(layers))

    def grow(self):
        require(len(self.layers)<8,"Depth limit")
        self.layers.extend([Block(),Block()])
        self.gain = torch.cat([self.gain,torch.zeros(2)])
        return list(self.layers[-2:].parameters())

    def encode(self,ids):
        x = self.embedding(ids) + self.position(torch.arange(ids.size(1),device=ids.device))
        hidden,activations = [],[]
        for coefficient,block in zip(self.gain,self.layers,strict=True):
            y,h = block(x)
            x = y if coefficient.item()==1 else (1.-coefficient)*x + coefficient*y
            hidden.append(x)
            activations.append(h)
        return hidden,activations

    def logits(self,state):
        return self.output(self.norm(state))

    def forward(self,ids):
        return self.logits(self.encode(ids)[0][-1])

    # Compatibility with the original optimizer loop. Ordinary signed weights
    # and GELU need neither projection nor calibrated activation thresholds.
    def constrain(self):
        pass

    def step_threshold(self,traces,valid):
        pass


@torch.inference_mode()
def stage_validation(net,batches,exits=False):
    """The trainer's progress callback, with ordinary logits and GELU activity."""
    net.eval()
    depth = len(net.layers)
    totals = torch.zeros(depth,2,dtype=torch.float64)
    fires = torch.zeros(depth,FF,dtype=torch.bool)
    prose = n = hits = 0
    for x,y,mask in batches:
        states,hidden = net.encode(x)
        keep = y!=loader.IGNORE
        gold = y[keep]
        n += len(gold)
        prose += int(mask.sum())
        for i,state in enumerate(states):
            fires[i] |= (hidden[i][keep] > 1e-6).any(0)
            if exits or i+1==depth:
                scores = net.logits(state[keep])
                losses = F.cross_entropy(scores,gold,reduction="none").double()
                require(torch.isfinite(losses).all(),"Non-finite validation loss")
                totals[i,0] += losses[mask].sum()
                totals[i,1] += losses[~mask].sum()
                if i+1==depth:
                    hits += int((scores.argmax(1)==gold).sum())
    logs = []
    for i,(a,b) in enumerate(totals.tolist()):
        row = dict(layer=i+1,silent=int((~fires[i]).sum()))
        if exits or i+1==depth:
            ce = (a+b)/n
            row.update(ce=ce,ppl=math.exp(ce),prose_ce=a/prose if prose else None,
                       exercises_ce=b/(n-prose) if prose<n else None)
        logs.append(row)
    return dict(targets=n,prose_targets=prose,next_token_accuracy=hits/n,layers=logs)


def inputs():
    require(SCHEDULE.is_file(),"Pre-existing mixed64 schedule required")
    schedule = json.loads(SCHEDULE.read_text())
    require(schedule["index_sha256"] == INDEX,"Unexpected shuffle")
    paths = [Path(__file__),SCHEDULE,p.DATA/"manifest.json",Path(loader.__file__),
             Path(controls.__file__),Path(fe.__file__),Path(p.__file__),p.ROOT/"network.py",p.ROOT/"CONTROLS.md"]
    manifest = json.loads((p.DATA/"manifest.json").read_text())
    for split in ("train","val"):
        for i in STAGES:
            for ext in ("bin","jsonl"):
                path = p.DATA/f"{split}_{i}.{ext}"
                require(fe.sha(path)==manifest["sha256"][path.name],"Changed corpus file")
                paths.append(path)
    hashes = {str(path.relative_to(p.ROOT.parent)):fe.sha(path) for path in paths}
    return dict(sources=hashes,shuffle=INDEX,seed=SEED,torch=str(torch.__version__),
                width=WIDTH,heads=HEADS,ff=FF,context=CONTEXT,split="val",
                architecture="standard pre-LayerNorm, causal self-attention, GELU, untied learned embeddings and output",
                phase_steps=schedule["steps"],
                phase_targets=[sum(v) for v in schedule["source_stage_tokens_by_phase"]])


def stage_check(stage,info):
    base = p.checkpoint_path(OUT,"standard",SEED,stage)
    log,weights = base.with_suffix(".json"),base.with_suffix(".pt")
    complete = base.with_suffix(".checked")
    hashes = {file.name:fe.sha(file) for file in (weights,log)}
    if complete.exists():
        require(json.loads(complete.read_text())==hashes,"Changed completed stage")
    row=json.loads(log.read_text())
    require((row["kind"],row["seed"],row["stage"],row["depth"],row["width"]) ==
            ("standard",SEED,stage,stage*2,WIDTH),"Stage identity mismatch")
    require(row["steps"]==row["history"][-1]["step"]==info["phase_steps"][stage-1] and
            row["targets"]==row["history"][-1]["tokens"]==info["phase_targets"][stage-1],
            "Incomplete stage")
    state = torch.load(weights,map_location="cpu",weights_only=True)
    require(all(state[k]==row[k] for k in ("kind","seed","stage","width","depth")),"Wrong checkpoint")
    net = StandardLM(layers=stage*2).eval()
    net.load_state_dict(state["weights"],strict=True)
    require(sum(x.numel() for x in net.parameters())==row["parameters"]==532608+33472*2*stage and
            torch.all(net.gain==1) and all(torch.isfinite(x).all() for x in net.parameters()),
            "Invalid completed model")
    if not complete.exists():
        p.write_json(complete,hashes)
    return net,hashes,row


def write_report(result):
    scores = result["language"]["aggregate"]
    lines = ["# Standard Transformer on shuffled v1", "",
             "A separate single-seed reference using the exact shuffled controls schedule. "
             "This run uses seed 101 and 10,001,748 training targets. It uses the same growing depth, "
             "early-exit loss, optimizer and phase learning rates as the shuffled custom models.", "",
             "The decoder has 800,384 parameters at depth eight. Its two causal attention heads "
             "include the current token. It uses learned absolute positions, pre-LayerNorm, "
             "GELU, width 64, feedforward width 128 and no dropout. All exits share one final "
             "normalization and linear vocabulary projection. Input and output weights are untied.", "",
             "| Validation targets | Count | Nats per token | Perplexity |",
             "|---|---:|---:|---:|"]
    for key in ("all","prose","exercises"):
        m = scores[key]
        lines.append(f"| {key} | {m['tokens']:,} | {m['ce']:.6f} | {m['ppl']:.3f} |")
    lines.extend(["","These are token-weighted scores from the final exit across all four validation lessons. "
                  "One seed and several architecture changes limit causal conclusions. No test data were used.",
                  "","[Metrics and hashes](summary.json) · [Source](../../../standard_v2.py)",""])
    file = OUT/"README.pending"
    file.write_text("\n".join(lines))
    file.replace(OUT/"README.md")


def train(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = inputs()
        record = OUT/"sources.json"
        if record.exists():
            require(json.loads(record.read_text())==info,"Study inputs changed")
        else:
            p.write_json(record,info)
        cfg = argparse.Namespace(kinds=["standard"],seeds=[SEED],stages=4,limit=None,width=64,
                fixed_depth=0,threads=threads,batch=24,lr=.003,final_only=False,tag=OUT.name,deadline=None)
        # The existing schedule is checked above. controls.schedule revalidates
        # its exact batch index list against that record, leaving it untouched.
        train_data = controls.schedule([p.dataset(i,"train",24) for i in STAGES])
        val = {i:p.dataset(i,"val",24) for i in STAGES}
        print("Verified v1 shuffle",INDEX,"threads",threads,flush=True)
        stages,hashes = [],{}
        for stage,batches in zip(STAGES,train_data,strict=True):
            base = p.checkpoint_path(OUT,"standard",SEED,stage)
            if base.with_suffix(".checked").exists():
                require(all(base.with_suffix(ext).is_file() for ext in (".json",".pt")),"Missing stage")
            # Reuse the original schedule, loss and optimizer code in this process.
            with patch.object(p,"ProgressiveLM",StandardLM), patch.object(p,"evaluate",stage_validation):
                p.train_one(cfg,"standard",SEED,stage,batches,val[stage],OUT)
            net,files,row = stage_check(stage,info)
            hashes.update(files)
            stages.append({k:row[k] for k in ("stage","depth","parameters","targets","steps","elapsed")})
        report = OUT/"summary.json"
        if report.is_file():
            result=json.loads(report.read_text())
            require(result["inputs"]==info and result["files"]==hashes,"Changed finished run")
        else:
            scores = fe.evaluate(val,net=net)
            require(scores["aggregate"]["all"]["tokens"]==256834 and
                    sum(info["phase_targets"])==10001748 and
                    abs(scores["stages"]["4"]["all"]["ce"]-row["validation"]["layers"][-1]["ce"])<1e-6,
                    "Inconsistent final validation")
            require(info==inputs(),"Source or data changed during training")
            result=dict(inputs=info,files=hashes,stages=stages,language=scores)
            p.write_json(report,result)
        write_report(result)
        print("Final validation",result["language"]["aggregate"],flush=True)


def check():
    """Synthetic compatibility checks. No corpus files or saved networks."""
    torch.set_num_threads(1)
    torch.manual_seed(11)
    net = StandardLM().eval()
    ids = torch.randint(0,p.VOCAB,(2,9))
    before = net(ids)
    x = net.embedding(ids)
    block = net.layers[0]
    q,k,v = block.qkv(block.norm1(x)).view(2,9,3,2,32).permute(2,0,3,1,4)
    allowed = torch.ones(9,9,dtype=torch.bool).tril()
    attention = (q@k.transpose(-1,-2)/math.sqrt(32)).masked_fill(~allowed,-math.inf).softmax(-1)
    manual = block.project((attention@v).transpose(1,2).reshape(2,9,64))
    torch.testing.assert_close(block.attention(x),manual)
    changed = ids.clone()
    changed[:,5:] += 1
    changed.remainder_(p.VOCAB)
    torch.testing.assert_close(net(changed)[:,:5],before[:,:5],rtol=0,atol=0)
    require(net.embedding.weight.data_ptr()!=net.output.weight.data_ptr(),"Tied input and readout")
    require(sum(v.numel() for v in net.parameters())==532608+33472*2,"Wrong parameter count")
    for _ in range(3):
        old = list(net.parameters())
        sentinel = net(ids)
        extra = net.grow()
        require([id(x) for x in old+extra]==[id(x) for x in net.parameters()],"Parameter order")
        require(torch.equal(sentinel,net(ids)),"Changed logits at depth growth")
        net.gain.fill_(1.)
    targets = torch.randint(0,p.VOCAB,(2,9))
    targets[0,-1] = loader.IGNORE
    batch = [(ids,targets,torch.arange(17)%2==0)]
    result = stage_validation(net,batch,exits=True)
    scores = fe.score_stage(batch,net=net)
    require(abs(scores["all"]["ce"]-result["layers"][-1]["ce"])<1e-7 and
            abs(scores["prose"]["ce"]-result["layers"][-1]["prose_ce"])<1e-7,"Mask mismatch")
    states,_ = net.encode(ids)
    loss = sum(F.cross_entropy(net.logits(states[i][:,-1]),targets[:,0]) * w for i,w in [(0,.2),(7,.8)])
    loss.backward()
    require(all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters()),"Gradient mismatch")
    print("Passed causal attention, untied exits, growth, optimizer order, validation masks and gradients")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run",action="store_true")
    cli.add_argument("--threads",type=int,choices=(1,2),default=2)
    args=cli.parse_args()
    check() if args.check else train(args.threads)
