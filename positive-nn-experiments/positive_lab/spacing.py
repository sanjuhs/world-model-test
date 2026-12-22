"""Compare relative-position biases with the same examples and varied questions.

Run python -m positive_lab.spacing. Add --far to also evaluate the exploratory
arm with layer-one distances >=4 bucketed together. Outputs stay under
positive_lab/runs/spacing. No training code reads validation or test rows.
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

from . import distance as d

BASE = Path(__file__).resolve().parent
OUT = BASE / "runs" / "spacing"
ARMS = {
    "no_second": "Layer 1 unchanged. All layer 2 distance biases frozen at 1.",
    "reference": "Both layers learn distance biases independently.",
    "far_tied": "As no_second, plus layer 1 uses one shared bias per head for offsets >=4.",
}


def make_net(kind, seed, arm):
    if arm not in ARMS or kind not in d.KINDS:
        raise ValueError((kind, arm))
    torch.manual_seed(seed)
    net = d.Tiny(kind, len(d.VOCAB), dim=d.WIDTH, layers=d.DEPTH).to("cpu")
    if arm in ("no_second", "far_tied"):
        # An equal additive logit bias cancels in normalized attention.
        # The causal mask and all content-dependent projections remain active.
        net.layers[1].bias.requires_grad_(False)
        assert (net.layers[1].bias == 1).all()
    if arm == "far_tied":
        # Keys >=4 positions back all use the same live parameter, including
        # its gradient. The first four distances retain their original IDs.
        net.layers[0].distance.clamp_(max=4)
    return net.eval()  # Use only prior batches for C's thresholds.


def train(net, rows, seed):
    order = torch.Generator().manual_seed(seed + 127)
    ids = torch.tensor([r["ids"] for r in rows])
    y = torch.tensor([r["answer"] for r in rows])
    views = {q: d.reframe(ids, q) for q in d.TRAIN}
    schedule = d.schedule(seed, "varied")
    opt = torch.optim.AdamW(net.parameters(), lr=d.LR, weight_decay=.001)
    history = []
    start = time.monotonic()
    for step, frame in enumerate(schedule, 1):
        indices = torch.randint(len(ids), (d.BATCH,), generator=order)
        opt.zero_grad(set_to_none=True)
        logits, traces = net(views[frame][indices])
        loss = F.cross_entropy(logits[-1], y[indices])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.project()
        d.calibrate_next(net, traces)
        if step == 1 or step % 100 == 0:
            history.append(dict(step=step, frame=frame, train_ce=loss.item()))
    assert all(torch.isfinite(p).all() for p in net.parameters())
    if net.kind == "C":
        assert all(p.min() >= 0 for p in net.parameters())
    if not net.layers[1].bias.requires_grad:
        assert (net.layers[1].bias == 1).all()
    return dict(seconds=time.monotonic() - start, history=history,
                batches={q: schedule.count(q) for q in d.TRAIN},
                tokens=sum(views[q].shape[1] * d.BATCH for q in schedule))


def summarize(rows, arms):
    summary = {}
    for kind in d.KINDS:
        summary[kind] = {}
        for arm in arms:
            selected = [r for r in rows if r["kind"] == kind and r["arm"] == arm]
            assert sorted(r["seed"] for r in selected) == sorted(d.SEEDS)
            summary[kind][arm] = {}
            for q in d.FRAMES:
                scores = {}
                for metric in ("all_four", "accuracy"):
                    values = [r["results"][q][metric] for r in selected]
                    scores[metric] = dict(min=min(values), median=statistics.median(values), max=max(values))
                summary[kind][arm][q] = scores
    return summary


def run_one(kind, seed, arm, train_rows, test, source):
    name = f"{kind}_{seed}_{arm}"
    file = OUT / (name + ".json")
    weights = OUT / (name + ".pt")
    if file.exists() and weights.exists():
        row = json.loads(file.read_text())
        if row["source_sha256"] == source and row["checkpoint_sha256"] == d.digest(weights):
            return row
    net = make_net(kind, seed, arm)
    info = train(net, train_rows, seed)
    torch.save(dict(state_dict=net.state_dict(), kind=kind, vocab=d.VOCAB,
                    dim=d.WIDTH, layers=d.DEPTH, seed=seed, arm=arm), weights)
    scores = d.evaluate(net, test)
    row = dict(kind=kind, seed=seed, arm=arm, training=info,
               results=scores, source_sha256=source, checkpoint_sha256=d.digest(weights))
    file.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print(name, "all_four", {q: round(v["all_four"], 4) for q, v in scores.items()}, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--far", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    arms = [arm for arm in ARMS if arm != "far_tied" or args.far]
    OUT.mkdir(parents=True, exist_ok=True)
    source = {p.name: d.digest(p) for p in (Path(__file__), BASE / "network.py",
              BASE / "distance.py", BASE / "stress.py", BASE.parent / "curriculum" / "binding.py")}
    raw = d.make_data()
    test = d.make_groups(raw["test"])
    rows = [run_one(kind, seed, arm, raw["train"], test, source)
            for seed in d.SEEDS for kind in d.KINDS for arm in arms]
    report = dict(exploratory=True, split="binding.test", distinct_stories=len(test["target"]) // 4,
                  frames={q: (s + " NAME").strip() for q, s in d.FRAMES.items()},
                  conditions={a: ARMS[a] for a in arms},
                  settings=dict(seeds=d.SEEDS, kinds=d.KINDS, steps=d.STEPS, batch=d.BATCH,
                                width=d.WIDTH, depth=d.DEPTH, lr=d.LR, train_rows=len(raw["train"]),
                                vocabulary=len(d.VOCAB), train_frames=d.TRAIN, cpu_threads=1),
                  summary=summarize(rows, arms), results=rows)
    destination = "summary_with_far.json" if args.far else "summary.json"
    (OUT / destination).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
