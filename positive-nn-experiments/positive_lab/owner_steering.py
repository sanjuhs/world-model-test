"""A query intervention on frozen sentence memories. See OWNER_STEERING.md."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from curriculum import owner_steering as scenes
from . import init_control as ctrl, scope
from .network import unit
from .tied_primary import ForwardAudit

OUT = scope.RUNS / "owner_steering"
ARMS = tuple(a + "_" + b for a in ctrl.INITS for b in ctrl.RULES)
EDITS = ("clean", "direct", "boost", "rotate", "absent", "four", "full", "half", "one")


def directions(key, n):
    """Return one unit vector per name. Select strictly by key, never by answer."""
    if key.ndim != 2 or not 0 < n <= key.shape[0]:
        raise ValueError("Invalid direction shape or size")
    columns = key.T[[scope.d.INDEX[name] for name in scope.d.NAMES]]
    order = columns.abs().argsort(dim=1, descending=True, stable=True)
    sparse = torch.zeros_like(columns)
    sparse.scatter_(1, order[:, :n], columns.gather(1, order[:, :n]))
    if not torch.all(sparse.norm(dim=1) > 0):
        raise ValueError("Zero direction")
    return F.normalize(sparse, dim=-1)


def queries(net, asked, target, absent):
    q = net.key.T[asked]
    vec = directions(net.key, 8)
    t = vec[target]
    def add(v, scale=2.):
        return F.normalize(q + scale * v, dim=-1)
    return torch.stack((q, net.key.T[target], add(t), add(t.roll(24, dims=-1)),
                        add(vec[absent]), add(directions(net.key, 4)[target]),
                        add(directions(net.key, 48)[target]), add(t, .5), add(t, 1.)))


def read(net, ids, lengths, q):
    """Recompute attention over all word positions, using the original value path."""
    context = scope.mask(ids, net.scope).float() @ (net.key.T[ids] * net.strength[ids].unsqueeze(-1))
    sim = (unit(context)[None, :, :, :] * q[:, :, None, :]).sum(-1)
    scores = 12. * sim + 4. * net.priority[ids]
    eligible = torch.arange(ids.size(1))[None, :] + 1 < lengths[:, None]
    attention = scores.exp() * eligible
    attention = attention / attention.sum(-1, keepdim=True)
    values = (net.value.T[ids].unsqueeze(0) * attention.unsqueeze(-1)).sum(-2)
    return 18. * (unit(values) @ net.read)


def inputs(pairs):
    rows = [torch.tensor(seq) for pair in pairs for seq in (pair.a, pair.b)]
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)
    lengths = torch.tensor([len(s) for s in rows])
    queried, target, absent = (torch.tensor([getattr(pair, key) for pair in pairs]).repeat_interleave(2)
                                for key in ("query", "target", "absent"))
    if not torch.equal(ids[torch.arange(len(ids)), lengths - 1], queried):
        raise ValueError("Query placement")
    if not all(scope.d.INDEX[n] == i for i,n in enumerate(scope.d.NAMES)):
        raise ValueError("Name indices must be contiguous from zero")
    return ids, lengths, queried, target, absent


def labels(pairs):
    gold = np.array([[pair.answer, pair.answer] for pair in pairs])
    wanted = np.array([[pair.target_a, pair.target_b] for pair in pairs])
    if np.any(gold == wanted) or np.any(wanted[:, 0] == wanted[:, 1]):
        raise ValueError("Ambiguous target")
    return gold, wanted


def metrics(pred, gold, wanted):
    if pred.shape != (len(EDITS), *gold.shape) or wanted.shape != gold.shape or gold.shape[1] != 2:
        raise ValueError("Expected paired predictions")
    valid = (pred[0] == gold).all(axis=-1)
    return {key: dict(redirect=int((valid & (x == wanted).all(axis=-1)).sum()),
                      retained=int((x == gold).all(axis=-1).sum()),
                      target_answers=int((x == wanted).sum()))
            for key,x in zip(EDITS,pred)}


def passes(scores, n):
    hits = scores["boost"]["redirect"]
    return 10*hits >= 9*n and 2*(hits - scores["rotate"]["redirect"]) >= n


@torch.inference_mode()
def run_model(net, batch):
    import contextlib
    ids, lengths, asked, target, absent = batch
    before = ctrl.fingerprint(net)
    if net.training or net.scope != "sentence":
        raise ValueError("Frozen sentence memories only")
    audit = ForwardAudit() if net.positive else None
    with audit if audit is not None else contextlib.nullcontext():
        q = queries(net, asked, target, absent)
        logits = read(net, ids, lengths, q)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    replacement = ids.clone()
    replacement[torch.arange(len(ids)), lengths-1] = target
    for i, x in enumerate((ids, replacement)):
        original, _ = net(x, lengths)
        torch.testing.assert_close(logits[i], original, rtol=1e-5, atol=1e-5)
        if not torch.equal(logits[i].argmax(-1), original.argmax(-1)):
            raise ValueError("Model parity")
    if before != ctrl.fingerprint(net):
        raise ValueError("Weights changed during inference")
    distances = (q - q[:1]).norm(dim=-1).mean(dim=-1).tolist()
    return (logits.argmax(-1).reshape(len(EDITS), -1, 2).numpy().astype("uint8"),
            dict(zip(EDITS,distances)), audit.ops if audit is not None else {})


def render(obj):
    n = obj["pairs"]
    records = obj["records"]
    raw = [x for x in records if x["arm"] == "dense_projected"]
    ok = sum(x["pass"] for x in raw)
    lines = ["# Redirecting a question before looking up the answer", "",
        f"**{ok}/5 dense nonnegative models passed.** The [fixed criterion](../../OWNER_STEERING.md) required four runs. Each needed to redirect at least 90% of paired stories and beat the rotated control by 50 percentage points.", "",
        "We added a fixed direction from the learned name key to the question vector. Eight of its 48 entries were nonzero. We then recomputed attention and let the model choose from all 62 words. No object labels entered the edit. The target person was supplied explicitly.", ""]
    example = obj["example"]
    for text in example["prompts"]:
        lines.extend(["> " + text.replace(" .", "."), ">",])
    lines.pop()
    lines += ["", f"First generated pair, steering toward **{example['name']}**. The first dense nonnegative model answered **{' / '.join(example['clean'])}** before the edit and **{' / '.join(example['boost'])}** after it. That person’s items were **{' / '.join(example['target'])}**.", "",
        "## Primary result by seed", "",
        f"All {n} pairs count, including any clean errors. A redirection requires both original answers correct and both new answers to follow the target person. The two stories exchange that person and a third person. The question and its correct answer stay unchanged. The last column counts pairs that stayed correct when we boosted a name absent from both stories.", "",
        "| Seed | Clean correct | Direct substitution | Eight entries | Rotated | Absent name, retained |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in raw:
        m = row["scores"]
        lines.append(f"| {row['seed']} | {m['clean']['retained']} | {m['direct']['redirect']} | {m['boost']['redirect']} | {m['rotate']['redirect']} | {m['absent']['retained']} |")
    lines += ["", "## Mean paired redirection by condition", "",
        "Every row averages five seeds. The main addition has length two before the combined query is normalized. Changing the dose holds eight coordinates fixed. Direct substitution changes the name in the question. A separate check verified that the recomputation reproduces the original model on both untouched and directly substituted inputs.", "",
        "| Initializer and update | Four | Eight | All 48 | Rotated | Dose 0.5 | Dose 1 | Direct | Absent name, retained |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        group = [r for r in records if r["arm"] == arm]
        def rate(edit,field="redirect"):
            return f"{mean(x['scores'][edit][field]/n for x in group):.2%}"
        values = [rate(k) for k in ("four", "boost", "full", "rotate", "half", "one", "direct")]
        lines.append("| " + " | ".join([arm, *values, rate("absent", "retained")]) + " |")
    lines += ["", "## Limits", "",
        "This is a deliberately wrong answer to the original question. The model has an explicit name slot. The direction comes from the named person’s own key and is reused across different objects. Rotation preserves the added vector’s length and values. It need not preserve alignment with the original question or displacement after normalization. The saved results include the mean displacement for every run. Signed models keep the signs of the selected entries.", "",
        "This tests whether a known key can redirect a specialized lookup. It cannot establish a dedicated neuron for a concept, spontaneous reasoning, or transfer to ordinary language models.", "",
        "[Fixed protocol](../../OWNER_STEERING.md) · [All seeds and hashes](summary.json) · [Predictions](predictions.npz) · [Paired generator](../../../curriculum/owner_steering.py) · [Source](../../owner_steering.py)", ""]
    return "\n".join(lines)


def study():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = OUT / "summary.json"
        files = [Path(__file__), Path(scenes.__file__), scope.ROOT/"OWNER_STEERING.md",
                 scope.ROOT/"init_control.py", scope.ROOT/"scope.py", scope.ROOT/"network.py",
                 scope.ROOT/"tied_primary.py", Path(scope.d.__file__)]
        sources = {path.name:scope.digest(path) for path in files}
        models = ctrl.unlock()
        pairs = scenes.cases()
        if len(pairs) != 500:
            raise ValueError("Expected 500 paired scenes")
        batch = inputs(pairs)
        gold, wanted = labels(pairs)
        stored = OUT / "predictions.npz"
        if saved.exists():
            obj = json.loads(saved.read_text())
            if obj["sources"] != sources or obj["sha256"] != scope.digest(stored):
                raise ValueError("Inputs changed. Preserve the earlier results.")
        else:
            results, predicted = [], []
            for arm in ARMS:
                for seed in ctrl.SEEDS:
                    name = f"{arm}_{seed}"
                    _, net, rec = models[name]
                    guesses, delta, forward = run_model(net,batch)
                    m = metrics(guesses, gold, wanted)
                    results.append({"arm":arm, "seed":seed, "sha256":rec["sha256"], "scores":m,
                                    "pass":passes(m,len(pairs)), "displacement":delta, "forward":forward})
                    predicted.append(guesses)
            np.savez_compressed(stored, predictions=np.stack(predicted), gold=gold, wanted=wanted,
                                prompts=batch[0].numpy(), lengths=batch[1].numpy(),
                                queried=batch[2].numpy(), target=batch[3].numpy(), absent=batch[4].numpy())
            def words(ids):
                return [scope.d.VOCAB[i] for i in ids]
            sample = dict(prompts=[scope.d.decode(x) for x in (pairs[0].a,pairs[0].b)],
                          name=scope.d.VOCAB[pairs[0].target], target=words(wanted[0]),
                          clean=words(predicted[0][0,0]), boost=words(predicted[0][2,0]))
            obj = dict(sources=sources, pairs=len(pairs), records=results, example=sample,
                       sha256=scope.digest(stored), edits=EDITS, torch=str(torch.__version__))
            scope.write_json(saved, obj)
        with np.load(stored, allow_pickle=False) as files:
            for field, x in zip(("prompts", "lengths", "queried", "target", "absent"), batch):
                np.testing.assert_array_equal(files[field], x.numpy())
            np.testing.assert_array_equal(files["gold"], gold)
            np.testing.assert_array_equal(files["wanted"], wanted)
            predictions = files["predictions"]
            if predictions.shape != (20,len(EDITS),500,2) or len(obj["records"]) != 20:
                raise ValueError("Missing predictions")
            for row, pred in zip(obj["records"], predictions):
                record = models[f"{row['arm']}_{row['seed']}"][2]
                scores = metrics(pred,gold,wanted)
                if (row["sha256"] != record["sha256"] or row["scores"] != scores
                        or row["pass"] != passes(scores,len(pairs))):
                    raise ValueError("Mismatch in stored scores")
        (OUT/"README.md").write_text(render(obj))
        print(OUT / "README.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.parse_args()
    study()
