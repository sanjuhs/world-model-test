"""Exploratory matched curriculum comparison. See runs/b_curriculum/PROTOCOL.md."""
import hashlib
import json
from pathlib import Path
import random
import statistics

import torch
from torch.nn import functional as F

from curriculum.binding import make_data, VOCAB
from .distance import reframe
from .network import Tiny
from .run import tensors, evaluate
from .stress import make_groups, metrics, predict, rate, digest

BASE = Path(__file__).resolve().parent
OUT = BASE / "runs" / "b_curriculum"
PROTOCOL = "7691e29173eec08936c3bc823799d1085406136012de8dfa45b1d8dd9cca51be"
KINDS = ("B", "signed")
SEEDS = (17, 29, 41, 53, 67)
ARMS = ("ordered", "shuffled")
STEPS, BATCH, EASY, TAIL = 600, 64, 120, 100
WIDTH, DEPTH, LR = 48, 2, .007
FRAMES = ("original", "short", "new_12")


def single_owner(ids):
    """Keep the matching clause in each prompt. No candidate or answer input."""
    name = ids[..., -1]
    matches = ((ids[..., 0] == name).int() + (ids[..., 5] == name).int())
    assert (matches == 1).all()
    clause = torch.where((ids[..., 0] == name).unsqueeze(-1), ids[..., :5], ids[..., 5:10])
    return torch.cat((clause, ids[..., 10:]), dim=-1)


def matched_batches(train, seed):
    x, y, _ = tensors(train)
    gen = torch.Generator().manual_seed(seed + 127)
    pairs = torch.randint(len(train) // 2, (STEPS, BATCH // 2), generator=gen)
    idx = (2 * pairs.unsqueeze(-1) + torch.arange(2)).flatten(1)
    X, Y = x[idx], y[idx]
    small = single_owner(X[:EASY])
    assert (small[:, :, 3] == Y[:EASY]).all()
    assert ((X[EASY:, :, 3] == Y[EASY:]).sum(1) == BATCH // 2).all()
    batches = list(zip(small, Y[:EASY])) + list(zip(X[EASY:], Y[EASY:]))
    assert sum(ids.numel() for ids, _ in batches) == 499200
    key = hashlib.sha256()
    for ids, targets in batches:
        key.update(ids.numpy().tobytes())
        key.update(targets.numpy().tobytes())
    return batches, key.hexdigest()


def order(seed, arm):
    if arm == "ordered":
        return list(range(STEPS))
    if arm != "shuffled":
        raise ValueError(arm)
    flags = [True] * EASY + [False] * (STEPS - EASY - TAIL)
    random.Random(seed + 765).shuffle(flags)
    easy_it, hard_it = iter(range(EASY)), iter(range(EASY, STEPS - TAIL))
    return [next(easy_it if easy else hard_it) for easy in flags] + list(range(STEPS - TAIL, STEPS))


def fit(kind, seed, batches, schedule):
    torch.manual_seed(seed)
    net = Tiny(kind, len(VOCAB), dim=WIDTH, layers=DEPTH).cpu()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.001)
    net.train()
    history = []
    for step, j in enumerate(schedule, 1):
        x, y = batches[j]
        opt.zero_grad(set_to_none=True)
        pred = net(x)[0][-1]
        loss = F.cross_entropy(pred, y)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.project()
        if step in (1, EASY, EASY + 1) or step % 100 == 0:
            history.append(dict(step=step, tokens=x.shape[1], batch_ce=loss.item()))
    assert all(p.isfinite().all() for p in net.parameters())
    if kind == "B":
        assert all(p.min() >= 0 for p in net.parameters())
        assert all(not layer.calibrated and (layer.threshold == 0).all() for layer in net.layers)
    return net.eval(), history


def score(net, primary, stress):
    result = evaluate(net, primary)[-1]
    ids, labels, _ = primary
    p = predict(net, ids)
    assert abs(result["accuracy"] - rate(p == labels)) < 1e-6
    result.update(pick_first=rate(p == ids[:, 3]), pick_second=rate(p == ids[:, 8]),
                  pick_other=rate((p != ids[:, 3]) & (p != ids[:, 8])),
                  strong=result["pair"] >= .90 and result["accuracy"] >= .95)
    groups = {frame: metrics(predict(net, reframe(stress["original"], frame)), stress)
              for frame in FRAMES}
    return {"primary": result, "stress": groups}


def summary(rows):
    reports = {}
    for kind in KINDS:
        models = {arm: [r for r in rows if r["kind"] == kind and r["arm"] == arm] for arm in ARMS}
        report = {}
        for arm, group in models.items():
            assert [r["seed"] for r in group] == list(SEEDS)
            report[arm] = {k: statistics.median(r["primary"][k] for r in group)
                           for k in ("accuracy", "pair", "pick_first", "pick_second", "pick_other")}
            report[arm]["strong_runs"] = sum(r["primary"]["strong"] for r in group)
            report[arm]["all_four"] = {q: statistics.median(r["stress"][q]["all_four"] for r in group)
                                       for q in FRAMES}
        deltas = [a["primary"]["pair"] - b["primary"]["pair"]
                  for a, b in zip(models["ordered"], models["shuffled"])]
        report.update(pair_delta_ordered_minus_shuffled=deltas, median_paired_delta=statistics.median(deltas))
        reports[kind] = report
    return reports


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert digest(OUT / "PROTOCOL.md") == PROTOCOL
    source = {p.name: digest(p) for p in (Path(__file__), BASE / "network.py", BASE / "run.py",
              BASE / "distance.py", BASE / "stress.py", BASE.parent / "curriculum/binding.py")}
    raw = make_data()
    primary = tensors(raw["test"])
    stress = make_groups(raw["test"])
    rows = []
    for seed in SEEDS:
        batches, key = matched_batches(raw["train"], seed)
        for kind in KINDS:
            for arm in ARMS:
                name = f"{kind}_{seed}_{arm}"
                path, weights = OUT / (name + ".json"), OUT / (name + ".pt")
                schedule = order(seed, arm)
                assert sorted(schedule) == list(range(STEPS))
                if path.exists() and weights.exists():
                    old = json.loads(path.read_text())
                    if (old["source_sha256"] == source and old["checkpoint_sha256"] == digest(weights)
                            and old["batches_sha256"] == key and old["schedule"] == schedule):
                        rows.append(old)
                        continue
                net, history = fit(kind, seed, batches, schedule)
                scores = score(net, primary, stress)
                torch.save(dict(state_dict=net.state_dict(), kind=kind, vocab=VOCAB,
                           dim=WIDTH, layers=DEPTH, seed=seed, arm=arm), weights)
                record = dict(kind=kind, seed=seed, arm=arm, schedule=schedule, history=history,
                              protocol_sha256=PROTOCOL, source_sha256=source, batches_sha256=key,
                              checkpoint_sha256=digest(weights), **scores)
                rows.append(record)
                path.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
                s = record["primary"]
                print(name, "pairs", round(s["pair"], 3), "second", round(s["pick_second"], 3),
                      "all four", [round(r["all_four"], 3) for r in scores["stress"].values()], flush=True)
    report = dict(exploratory=True, protocol_sha256=PROTOCOL, source_sha256=source,
                  settings=dict(seeds=SEEDS, models=KINDS, orders=ARMS, width=WIDTH, layers=DEPTH,
                                steps=STEPS, easy_steps=EASY, matched_tail=TAIL, batch=BATCH, lr=LR,
                                input_tokens=499200, cpu_threads=1, primary_pairs=len(raw["test"])//2,
                                distinct_stories=len(stress["target"])//4),
                  summary=summary(rows), records=[{k: v for k, v in r.items()
                     if k not in ("history", "schedule", "source_sha256")} for r in rows])
    (OUT / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
