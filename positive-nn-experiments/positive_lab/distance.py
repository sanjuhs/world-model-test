"""Exploratory query-length intervention, separate from the primary comparison.

Run from the experiment directory with python -m positive_lab.distance.
Only the 10-token story and the queried name come from each training prompt.
A batch gets one frame, chosen independently of examples and labels. C uses
previous batches only for thresholds, including in the matched fixed control.
There is no tuning, test selection, padding or intervention at inference.
"""
import json
from pathlib import Path
import random
import statistics
import time

import torch
from torch.nn import functional as F

from curriculum.binding import encode, make_data, VOCAB
from .network import Tiny
from .stress import make_groups, metrics, digest, predict, PRIMARY, SEEDS

BASE = Path(__file__).resolve().parent
OUT = BASE / "runs" / "distance"
STEPS, BATCH, WIDTH, DEPTH, LR = 600, 64, 48, 2, .007
FRAMES = {
    "original": "Item kept by",  # 14 tokens total
    "alt_train": "kept by",     # 13
    "short": "Item by",         # 13, words held out as a frame
    "new_14": "the Item by",    # 14, alternative frame
    "new_12": "by",             # 12, compressed cue
    "name_only": "",            # 11, no cue
}
TRAIN = ("original", "alt_train")
KINDS = ("C", "signed")


def reframe(ids, label):
    """No labels, candidate indices or order flags participate in this edit."""
    prefix = ids.new_tensor(encode(FRAMES[label])).expand(len(ids), -1)
    return torch.cat((ids[:, :10], prefix, ids[:, -1:]), 1)


def schedule(seed, arm, steps=STEPS):
    if arm == "fixed":
        return ["original"] * steps
    if arm != "varied" or steps % 2:
        raise ValueError("Expected a balanced even-length schedule")
    labels = list(TRAIN) * (steps // 2)
    random.Random(seed + 235).shuffle(labels)
    return labels


@torch.no_grad()
def calibrate_next(net, traces):
    """Only after backward. No dependence on any current or future evaluation example."""
    if net.kind != "C":
        return
    for block, (_, _, _, _, _, z) in zip(net.layers, traces):
        block.threshold.lerp_(z.detach().mean((0, 1)), .08 if block.calibrated else 1.)
        block.calibrated.fill_(True)


def fit(training, kind, seed, arm):
    order = torch.Generator().manual_seed(seed + 127)
    torch.manual_seed(seed)
    net = Tiny(kind, len(VOCAB), dim=WIDTH, layers=DEPTH)
    # Disable in-forward EMA. Tiny has no dropout or train-only behavior
    # besides threshold calibration. Gradients stay enabled.
    net.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.001)
    ids = torch.tensor([r["ids"] for r in training])
    y = torch.tensor([r["answer"] for r in training])
    views = {q: reframe(ids, q) for q in TRAIN}
    labels = schedule(seed, arm)
    history = []
    start = time.monotonic()
    for step, frame in enumerate(labels, 1):
        j = torch.randint(len(ids), (BATCH,), generator=order)
        opt.zero_grad(set_to_none=True)
        logits, traces = net(views[frame][j])
        loss = F.cross_entropy(logits[-1], y[j])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.project()
        calibrate_next(net, traces)
        if step % 100 == 0 or step == 1:
            history.append(dict(step=step, frame=frame, train_ce=loss.item()))
    assert all(p.isfinite().all() for p in net.parameters())
    if kind == "C":
        assert all(p.min() >= 0 for p in net.parameters())
    return net, dict(train_seconds=time.monotonic() - start, history=history,
                     batches={q: labels.count(q) for q in TRAIN},
                     tokens=sum(views[q].numel() // len(ids) * BATCH for q in labels))


def primary(kind, seed):
    """Original checkpoint comparison on the same held-out frames."""
    state = torch.load(PRIMARY / f"{kind}_{seed}.pt", weights_only=True, map_location="cpu")
    assert state["kind"] == kind and state["vocab"] == VOCAB
    assert state["layers"] == DEPTH and state["dim"] == WIDTH
    net = Tiny(kind, len(VOCAB), dim=WIDTH, layers=DEPTH)
    net.load_state_dict(state["state_dict"])
    return net.eval()


def evaluate(net, test):
    assert not net.training
    return {q: metrics(predict(net, reframe(test["original"], q)), test)
            for q in FRAMES}


def summarize(rows):
    summary = {}
    for kind in KINDS:
        summary[kind] = {}
        for arm in ("primary", "fixed", "varied"):
            selected = [r for r in rows if r["kind"] == kind and r["arm"] == arm]
            assert sorted(r["seed"] for r in selected) == sorted(SEEDS)
            summary[kind][arm] = {}
            for q in FRAMES:
                scores = {}
                for metric in ("all_four", "accuracy"):
                    vals = [r["results"][q][metric] for r in selected]
                    scores[metric] = dict(min=min(vals), median=statistics.median(vals), max=max(vals))
                summary[kind][arm][q] = scores
    return summary


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    source = {p.name: digest(p) for p in (Path(__file__), BASE / "network.py",
              BASE / "stress.py", BASE.parent / "curriculum" / "binding.py")}
    raw = make_data()
    test = make_groups(raw["test"])
    records = []
    for seed in SEEDS:
        for kind in KINDS:
            for arm in ("primary", "fixed", "varied"):
                name = f"{kind}_{seed}_{arm}"
                record_file = OUT / (name + ".json")
                weights = OUT / (name + ".pt")
                if arm == "primary":
                    weights = PRIMARY / f"{kind}_{seed}.pt"
                if record_file.exists() and weights.exists():
                    previous = json.loads(record_file.read_text())
                    if previous["source_sha256"] == source and previous["checkpoint_sha256"] == digest(weights):
                        records.append(previous)
                        continue
                if arm == "primary":
                    net, info = primary(kind, seed), {"loaded_primary": True}
                else:
                    net, info = fit(raw["train"], kind, seed, arm)
                    torch.save(dict(state_dict=net.state_dict(), kind=kind, vocab=VOCAB,
                                    dim=WIDTH, layers=DEPTH), weights)
                results = evaluate(net, test)
                row = dict(kind=kind, seed=seed, arm=arm, results=results, training=info,
                           source_sha256=source, checkpoint_sha256=digest(weights))
                records.append(row)
                record_file.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
                print(name, "all-four", {q: round(v["all_four"], 4) for q, v in results.items()}, flush=True)
    report = dict(exploratory=True, split="binding.test", distinct_stories=len(test["target"]) // 4,
                  frames={q: (s + " NAME").strip() for q, s in FRAMES.items()},
                  methods=dict(primary="Saved original checkpoints. Current batch calibration for C.",
                               fixed="Retrained original frame. C calibrated only after each batch.",
                               varied="Retrained with equal numbers of original and alt_train batches. C calibrated only after each batch."),
                  settings=dict(seeds=SEEDS, kinds=KINDS, steps=STEPS, batch=BATCH, width=WIDTH,
                                depth=DEPTH, lr=LR, train_rows=len(raw["train"]), vocabulary=len(VOCAB)),
                  summary=summarize(records), results=records)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
