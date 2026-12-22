"""Fixed, last-token agreement lessons for the six paired LM arms.

Run only with --run --deadline UNIX_SECONDS. A trained start uses the original
fourth-stage checkpoint. A random start uses its matched untrained control.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from curriculum import agreement
from curriculum.loader import BOS
from . import agreement_eval as ae, progression as p
from .agreement_eval import ARMS, SEEDS, require

OUT = p.RUNS / "number_lessons"
PLAN = p.ROOT / "NUMBER_LESSONS.md"
SETTINGS = dict(epochs=4, groups=320, batch=32, shuffle_seed=191227, lr=.001,
                betas=[.9,.95], weight_decay=.01, clip=1., vocab=4096,
                depth=8, width=64, threads=2, loss="last_position_full_vocabulary",
                threshold="all_positions_A_C")


def key(arm, seed, trained):
    require(arm in ARMS and seed in SEEDS and type(trained) is bool, "Invalid lesson identity")
    return f"{arm}_{seed}_" + ("trained" if trained else "random")


def _sha(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        x = np.asarray(array, dtype="<i8")
        h.update(str(x.shape).encode())
        h.update(x.tobytes(order="C"))
    return h.hexdigest()


@dataclass(frozen=True)
class Lessons:
    # Equality between independently verified cohorts compares their digests.
    x: torch.Tensor = field(compare=False)       # [320 quartets, 4 prompts, 6 tokens]
    y: torch.Tensor = field(compare=False)       # [320 quartets, 4 targets]
    order: torch.Tensor = field(compare=False)   # [4 epochs, 40 minibatches, 8 quartets]
    data_sha256: str
    order_sha256: str


def lessons():
    prompts, nouns, suffixes, choices, _ = agreement.build()
    x = torch.as_tensor(prompts, dtype=torch.long)
    require(x.shape == (40,16,2,6) and (len(nouns),len(suffixes)) == (40,16),
            "Incomplete agreement grid")
    require((x[...,0] == BOS).all() and x.min() >= 0 and x.max() < 4096 and
            x[...,1].unique().numel() == 1 and x[:,0,:,2].unique().numel() == 80 and
            (x[...,2] == x[:,:1,:,2]).all() and (x[...,3:] == x[:1,:,:1,3:]).all(),
            "Changed subject or suffix positions")
    require((x[:,::2,:,:-1] == x[:,1::2,:,:-1]).all() and
            (x[:,::2,:,-1] != x[:,1::2,:,-1]).all(), "Incomplete suffix pairs")
    require(len(choices) == len(set(choices)) == 2 and min(choices) >= 0 and max(choices) < 4096,
            "Invalid verb IDs")
    # Flatten in noun, adjacent suffix pair, suffix number, subject number order.
    x = x.reshape(320,4,6)
    y = torch.tensor(choices, dtype=torch.long).repeat(320,2)
    rng = np.random.default_rng(SETTINGS["shuffle_seed"])
    order = np.stack([rng.permutation(320) for _ in range(4)]).reshape(4,40,8)
    return Lessons(x,y,torch.from_numpy(order),_sha(x,y),_sha(order))


def inputs():
    """Authenticate the previous study and bind all additional inputs by relative path."""
    sources, checks = ae.verify_sources()
    root = p.ROOT.parent
    for file in (Path(__file__), PLAN, *(p.DATA/f"train_{i}.bin" for i in range(1,5))):
        sources[str(file.relative_to(root))] = ae.digest(file)
    for (arm,seed), sha in checks.items():
        path = p.RUNS / ae.group(arm) / f"{arm}_{seed}_s4.pt"
        sources[str(path.relative_to(root))] = sha
    return sources, checks, lessons()


def _validate(net, adapted=False):
    require(not any(m.training for m in net.modules()) and torch.all(net.gain == 1),
            "Expected all eight layers active in evaluation mode")
    require(len(net.layers) == 8 and sum(x.numel() for x in net.parameters()) == 788481,
            "Unexpected model size")
    for x in net.state_dict().values():
        if x.is_floating_point():
            ae.check_tensor(x, net.kind != "signed")
    if adapted and net.kind in ("A","C"):
        require(all(layer.calibrated.item() for layer in net.layers), "Missing threshold calibration")


def _start(arm, seed, trained, cohort):
    sources, checks, data = cohort
    name = key(arm,seed,trained)
    sha = checks[arm,seed] if trained else None
    net = ae.model(arm,seed,sha)
    _validate(net)
    meta = dict(key=name, arm=arm, seed=seed, trained=trained, start_checkpoint_sha256=sha,
                start_state_sha256=ae.fingerprint(net), sources=sources, data_sha256=data.data_sha256,
                order_sha256=data.order_sha256, choices=data.y[0,:2].tolist(), settings=SETTINGS,
                torch=str(torch.__version__), numpy=np.__version__)
    return net, meta


def _deadline(deadline):
    if time.time() >= deadline:
        raise TimeoutError("Lesson deadline reached")


def fit(net, data, deadline):
    """Online mean cross-entropy per epoch. No evaluation or checkpoint selection."""
    require(torch.all(net.gain == 1) and all(x.requires_grad for x in net.parameters()),
            "Inactive layers or frozen parameters")
    _deadline(deadline)
    opt = torch.optim.AdamW(net.parameters(), lr=SETTINGS["lr"], betas=tuple(SETTINGS["betas"]),
                            weight_decay=SETTINGS["weight_decay"])
    net.train()
    require(not any(layer.training for layer in net.layers), "In-forward calibration is enabled")
    losses = []
    for epoch in data.order:
        values = []
        for groups in epoch:
            _deadline(deadline)
            ids = data.x[groups].flatten(0,1)
            target = data.y[groups].flatten()
            opt.zero_grad(set_to_none=True)
            states, traces = net.encode(ids)
            scores = net.logits(states[-1][:,-1])
            require(scores.shape == (len(target),4096), "Wrong readout shape")
            loss = F.cross_entropy(scores,target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),SETTINGS["clip"],error_if_nonfinite=True)
            opt.step()
            net.constrain()
            if net.kind in ("A","C"):
                net.step_threshold(traces,torch.ones_like(ids,dtype=torch.bool))
            values.append(loss.item())
        losses.append(math.fsum(values)/len(values))
    net.eval()
    require(torch.all(net.gain == 1) and all(map(math.isfinite,losses)), "Invalid adaptation")
    return losses


def _read(net, meta, pt, sidecar):
    rec = json.loads(sidecar.read_text())
    raw = pt.read_bytes()
    require(all(rec[k] == v for k,v in meta.items()) and
            rec["checkpoint_sha256"] == hashlib.sha256(raw).hexdigest(), "Changed lesson inputs or weights")
    require(rec["steps"] == 160 and len(rec["epoch_loss"]) == 4 and
            all(math.isfinite(x) and x >= 0 for x in rec["epoch_loss"]), "Incomplete training record")
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    require(saved["metadata"] == {k:v for k,v in rec.items() if k != "checkpoint_sha256"},
            "Metadata and checkpoint disagree")
    net.load_state_dict(saved["weights"], strict=True)
    net.eval()
    _validate(net, adapted=True)
    require(ae.fingerprint(net) == rec["state_sha256"], "Changed adapted state")
    return net


def load(arm, seed, trained, cohort=None):
    """Return an adapted eval-mode net. True denotes a pretrained start.

    A cohort reader can reuse inputs() across calls and recheck it afterwards.
    Weight, state, starting checkpoint and sidecar checks still run for each net.
    """
    net, meta = _start(arm,seed,trained,inputs() if cohort is None else cohort)
    path = OUT/meta["key"]
    return _read(net,meta,path.with_suffix(".pt"),path.with_suffix(".json"))


def _saved(net, meta):
    """Resume only complete, verified runs. The JSON sidecar commits the pair."""
    path = OUT/meta["key"]
    pt, log = path.with_suffix(".pt"), path.with_suffix(".json")
    tmp, pending = path.with_suffix(".tmp"), path.with_suffix(".pending")
    if log.exists():
        require(pt.is_file() and not pending.exists(), "Inconsistent lesson files")
        _read(net,meta,pt,log)
    elif pending.exists():
        # Recover a crash between writing the two temporary files and committing both.
        require(pt.exists() != tmp.exists(), "Ambiguous pending checkpoint")
        _read(net,meta,pt if pt.exists() else tmp,pending)
        if not pt.exists():
            tmp.replace(pt)
        pending.replace(log)
    else:
        require(not pt.exists(), "Orphaned checkpoint")
        return False
    return True


def _save(net, meta, losses):
    _validate(net, adapted=True)
    path = OUT/meta["key"]
    tmp, pending = path.with_suffix(".tmp"), path.with_suffix(".pending")
    require(not any(path.with_suffix(ext).exists() for ext in (".json",".pt",".pending")),
            "Refusing to replace a prior run")
    rec = dict(meta, steps=160, epoch_loss=losses, state_sha256=ae.fingerprint(net))
    torch.save(dict(weights=net.state_dict(),metadata=rec),tmp)
    p.write_json(pending, dict(rec,checkpoint_sha256=ae.digest(tmp)))
    _saved(net,meta)


def run(deadline):
    _deadline(deadline)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cohort = inputs()
        data = cohort[2]
        require(data.order.shape == (4,40,8), "Expected 160 batches")
        for arm in ARMS:
            for seed in SEEDS:
                for trained in (True,False):
                    _deadline(deadline)
                    net, meta = _start(arm,seed,trained,cohort)
                    if _saved(net,meta):
                        print(meta["key"],"verified",flush=True)
                        continue
                    losses = fit(net,data,deadline)
                    _save(net,meta,losses)
                    print(meta["key"],"complete",losses,flush=True)
        require(inputs() == cohort, "Sources or inputs changed during the lessons")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",action="store_true",required=True)
    cli.add_argument("--deadline",type=int,required=True)
    args = cli.parse_args()
    try:
        run(args.deadline)
    except (BlockingIOError, TimeoutError) as exc:
        cli.exit(2, f"Cannot continue. {exc}\n")
