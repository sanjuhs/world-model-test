"""Read-only name-boost export. Only the parity harness receives prediction IDs."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from curriculum import owner_steering as scenes
from positive_lab import owner_steering as steer, scope
from . import export
from .export import check

EDITS = ("clean", "direct", "boost", "rotate", "absent", "four", "full", "half", "one")
N = 500
# The study indexed sources by basename. Its owner_steering.py entry identifies
# the generator. Pin the separate scorer and the frozen report at export time.
SCORER = "44cbecf221d56df7f8b0bedfb1ec59e16b0c427db2b41879ea692aee9cd906a9"
SUMMARY = "f72b13a4f2ceff597ca7e95e101b0e3a60c0acfd51ae62f1527502e283eef46d"


def _study():
    report = (steer.OUT/"summary.json").read_bytes()
    check(hashlib.sha256(report).hexdigest() == SUMMARY, "Changed steering summary")
    obj = json.loads(report)
    sources = [Path(scenes.__file__), scope.ROOT/"OWNER_STEERING.md", scope.ROOT/"init_control.py",
               scope.ROOT/"scope.py", scope.ROOT/"network.py", scope.ROOT/"tied_primary.py",
               Path(scope.d.__file__)]
    check({p.name:scope.digest(p) for p in sources} == obj["sources"] and
          scope.digest(Path(steer.__file__)) == SCORER, "Changed steering source")
    check(steer.EDITS == tuple(obj["edits"]) == EDITS and obj["pairs"] == N and
          obj["torch"] == str(torch.__version__), "Unexpected steering settings")
    data = (steer.OUT/"predictions.npz").read_bytes()
    check(hashlib.sha256(data).hexdigest() == obj["sha256"], "Changed prediction archive")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return obj, dict(archive)


def _pairs(pairs):
    """Check the swap, name and item roles, and coverage independently of predictions."""
    check(scenes.RING == export.init.RING and len(pairs) == len(set(pairs)) == N, "Wrong scene cohort")
    with patch.object(scope.d, "PAIR_SEED", scenes.RING):
        split = {tuple(sorted(scope.d.INDEX[n] for n in key)): v for key,v in scope.d.pairs().items()}
    held = Counter()
    result = []
    for p in pairs:
        names = {p.query, p.target, p.other, p.absent}
        nouns = {p.answer, p.target_a, p.target_b}
        check(len(names) == 4 and names <= set(range(20)) and len(nouns) == 3 and
              nouns <= set(export.NOUNS), "Invalid roles")
        swap = {p.target:p.other, p.other:p.target}
        check(tuple(swap.get(t,t) for t in p.a) == p.b and p.absent not in p.a,
              "Expected a name-only swap")
        for story, first, second in ((p.a,p.target_a,p.target_b),(p.b,p.target_b,p.target_a)):
            owners = [t for t in story[:-1] if t < 20]
            items = [t for t in story if t in nouns]
            check(story[-1] == p.query and len(owners) == len(items) == 3 and
                  dict(zip(owners,items)) == {p.query:p.answer,p.target:first,p.other:second},
                  "Story and role metadata disagree")
        held[tuple(sorted((p.target_a,p.target_b)))] += 1
        check(all(split[tuple(sorted((p.answer,t)))] == "train" for t in (p.target_a,p.target_b)),
              "Incorrect fixed-answer partition")
        result.append(dict(asdict(p), a=list(p.a), b=list(p.b)))
    check(held == {k:20 for k,v in split.items() if v=="test"}, "Incomplete withheld pairs")
    return result


def _verify_archive(data, pairs, obj, report):
    batch = steer.inputs(pairs)
    gold, wanted = steer.labels(pairs)
    arrays = dict(zip(("prompts","lengths","queried","target","absent"), (v.numpy() for v in batch)))
    arrays.update(gold=gold,wanted=wanted)
    check(set(data) == set(arrays) | {"predictions"}, "Incorrect archive fields")
    for key, ref in arrays.items():
        check(ref.dtype == data[key].dtype and np.array_equal(ref,data[key]), f"Mismatch in {key}")
    pred = data["predictions"]
    order = [(arm,seed) for arm in steer.ARMS for seed in export.init.SEEDS]
    check(pred.dtype == np.uint8 and pred.shape == (20,9,N,2) and pred.max() < len(scope.d.VOCAB),
          "Invalid prediction IDs")
    check([(r["arm"],r["seed"]) for r in obj["records"]] == order, "Incorrect model order")
    hashes = {(r["arm"],r["seed"]):r["checkpoint_sha256"] for r in report["records"]}
    for key, rec, ids in zip(order,obj["records"],pred,strict=True):
        check(hashes[key] == rec["sha256"], "Checkpoint hash mismatch")
        scores = steer.metrics(ids, gold, wanted)
        check(rec["scores"] == scores and rec["pass"] == steer.passes(scores,N),
              "Saved predictions and counts disagree")
    return batch[2:]


@torch.no_grad()
def _edits(net, batch, rec):
    """Verify the fixed per-name directions and displacement without running the memory."""
    asked, target, absent = batch
    check(not net.training and net.scope == "sentence", "Expected a frozen sentence memory")
    # Match the scorer's contiguous row layout so float32 reductions are identical.
    keys = net.key.T[:20].contiguous()
    # Rank each name once, breaking ties by increasing coordinate number.
    order = np.argsort(-keys.abs().numpy(), kind="stable", axis=1)
    def bank(k):
        take = torch.from_numpy(order[:,:k].copy())
        vec = torch.zeros_like(keys).scatter_(1, take, keys.gather(1, take))
        return F.normalize(vec, dim=-1)
    small, main, full = (bank(k) for k in (4,8,48))
    q = keys[asked]
    v = main[target]
    def add(delta):
        return F.normalize(q + delta, dim=-1)
    expected = torch.stack([q, keys[target], add(2*v), add(2*v.roll(24,-1)), add(2*main[absent]),
                            add(2*small[target]), add(2*full[target]), add(.5*v), add(v)])
    check(torch.equal(expected,steer.queries(net,asked,target,absent)), "Per-name query edit mismatch")
    distances = (expected - q).norm(dim=-1).mean(dim=-1).tolist()
    check(rec["displacement"] == dict(zip(EDITS, distances)), "Query displacement mismatch")


def build():
    """Return (browser bundle, separate stored IDs [10][9][500][2]) as plain Python data."""
    torch.set_num_threads(1)
    obj, data = _study()
    report, models = export._load()
    cases = scenes.cases()
    bundle = dict(vocab=list(scope.d.VOCAB), models=[], pairs=_pairs(cases), edits=list(EDITS), stats=[])
    batch = _verify_archive(data, cases, obj, report)
    index = {(r["arm"],r["seed"]):i for i,r in enumerate(obj["records"])}
    expected = []
    for (rule,seed), (net,row) in zip(export.ORDER,models,strict=True):
        key = ("dense_"+rule,seed)
        i = index[key]
        rec = obj["records"][i]
        check(key == (row["arm"],row["seed"]) and row["checkpoint_sha256"] == rec["sha256"],
              "Wrong dense model")
        _edits(net,batch,rec)
        bundle["models"].append(dict(rule=rule, seed=seed, sha256=rec["sha256"],
            **{name:export._matrix(getattr(net,name)) for name in export.MATRICES},
            strength=net.strength.detach().tolist(), priority=net.priority.detach().tolist()))
        bundle["stats"].append(rec["scores"])
        expected.append(data["predictions"][i].tolist())
    check(len(bundle["models"]) == 10 and len(bundle["vocab"]) == 62, "Incomplete bundle")
    return bundle, expected
