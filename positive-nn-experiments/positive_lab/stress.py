"""Exploratory tests on frozen primary48 checkpoints. Run from the experiment root
with python -m positive_lab.stress. No training, selection or model file writes.
"""
import hashlib
import json
from pathlib import Path
import statistics

import torch

from curriculum.binding import INDEX, VOCAB, make_data
from .network import Tiny

BASE = Path(__file__).resolve().parent
PRIMARY = BASE / "runs" / "primary48"
OUT = BASE / "runs" / "controls"
KINDS = ("signed", "A", "B", "C")
SEEDS = (17, 29, 41, 53, 67)


def make_groups(rows):
    """Four rows per distinct story, indexed by (clause order, queried person).

    Queries keep their identity when clauses reverse. Repeated source stories
    map back to a single group via source_index. No train or validation nouns
    are introduced as novel pairings during the distractor substitution.
    """
    stories, source_index, neighbors = {}, [], {}
    for row in rows:
        ids = row["ids"]
        (a, x), (b, y) = story = tuple(sorted(((ids[0], ids[3]), (ids[5], ids[8]))))
        assert a != b and x != y and dict(story)[ids[-1]] == row["answer"]
        source_index.append(stories.setdefault(story, len(stories)))
        neighbors.setdefault(x, set()).add(y)
        neighbors.setdefault(y, set()).add(x)
    assert all(len(pool) == 2 for pool in neighbors.values())
    inputs, answers, rivals, changed = [], [], [], []
    for story in stories:
        for (a, x), (b, y) in (story, story[::-1]):
            for who, target in story:
                ids = [a, INDEX["kept"], INDEX["the"], x, INDEX["."],
                       b, INDEX["kept"], INDEX["the"], y, INDEX["."],
                       INDEX["Item"], INDEX["kept"], INDEX["by"], who]
                inputs.append(ids)
                answers.append(target)
                rival = x if who == b else y
                rivals.append(rival)
                edit = ids.copy()
                replacement, = neighbors[target] - {rival}
                edit[3 if who == b else 8] = replacement
                changed.append(edit)
    ids = torch.tensor(inputs)
    fixed = ids.clone()
    fixed[:, -1] = INDEX["Ada"]
    return dict(original=ids, short=torch.cat((ids[:, :11], ids[:, 12:]), 1),
                constant_query=fixed, distractor=torch.tensor(changed),
                target=torch.tensor(answers), rival=torch.tensor(rivals),
                source_index=torch.tensor(source_index))


def gap_distance():
    """Drop 'kept' from the question but keep the old coordinates of all tokens."""
    pos = torch.tensor([*range(11), 12, 13])
    return (pos[:, None] - pos[None, :]).abs()


@torch.inference_mode()
def predict(net, ids, restore_gap=False):
    # For the rescue intervention only, retain original distances across the
    # omitted word. There is no dummy position, extra key or replacement value.
    backups = []
    try:
        if restore_gap:
            assert ids.shape[1] == 13
            for layer in net.layers:
                backups.append(layer.distance)
                layer.distance = gap_distance()
        preds = []
        for batch in ids.split(256):
            scores = net(batch)[0][-1]
            if not torch.isfinite(scores).all():
                raise ValueError("Nonfinite logits")
            preds.append(scores.argmax(-1))
        return torch.cat(preds)
    finally:
        for layer, distance in zip(net.layers, backups):
            layer.distance = distance


def rate(mask):
    return mask.double().mean().item()


def metrics(pred, data):
    """Full vocabulary argmax only. Check order invariance and query sensitivity."""
    correct = pred.eq(data["target"]).view(-1, 2, 2)
    exact = correct.all(2).all(1)
    pair = pred.view(-1, 2, 2)
    return dict(accuracy=rate(correct),
                both_queries=rate(correct.all(2)),
                both_orders=rate(correct.all(1)),
                all_four=rate(exact),
                all_four_count=int(exact.sum()),
                all_four_source_weighted=rate(exact[data["source_index"]]),
                order_invariant=rate(pair[:, 0, :] == pair[:, 1, :]),
                query_changes_prediction=rate(pair[:, :, 0] != pair[:, :, 1]))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def score(kind, seed, data):
    stem = PRIMARY / f"{kind}_{seed}"
    record = json.loads(stem.with_suffix(".json").read_text())
    assert record["seed"] == seed and record["kind"] == kind
    for file in (BASE / "network.py", BASE / "run.py", BASE.parent / "curriculum/binding.py"):
        assert digest(file) == record["source_sha256"][file.name], file
    weights = stem.with_suffix(".pt")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    assert state["vocab"] == VOCAB and state["kind"] == kind
    net = Tiny(kind, len(VOCAB), dim=state["dim"], layers=state["layers"])
    net.load_state_dict(state["state_dict"], strict=True)
    net.eval()
    original = predict(net, data["original"])
    short = predict(net, data["short"])
    fixed = predict(net, data["constant_query"])
    restored = predict(net, data["short"], restore_gap=True)
    changed = predict(net, data["distractor"])
    target = data["target"]
    fixed_metrics = metrics(fixed, data)
    assert fixed_metrics["accuracy"] <= .5 and fixed_metrics["query_changes_prediction"] == 0.
    # The distractor intervention changes a different token for each query,
    # so it is a matched row comparison rather than a four-query group.
    return dict(kind=kind, seed=seed, checkpoint_sha256=digest(weights),
                original=metrics(original, data), short=metrics(short, data),
                short_restored_distance=metrics(restored, data), constant_query=fixed_metrics,
                distractor=dict(accuracy=rate(changed == target),
                                invariant=rate(changed == original),
                                both_correct=rate((original == target) & (changed == target))))


def summarize(results):
    out = {}
    for kind in KINDS:
        rows = [r for r in results if r["kind"] == kind]
        out[kind] = {}
        for condition in ("original", "short", "short_restored_distance", "constant_query", "distractor"):
            out[kind][condition] = {}
            for key in rows[0][condition]:
                values = [r[condition][key] for r in rows]
                out[kind][condition][key] = dict(min=min(values), median=statistics.median(values), max=max(values))
    return out


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data = make_groups(make_data()["test"])
    definitions = {
        "original": "Two unchanged bindings, both queries, two orders. Final full-vocabulary argmax.",
        "short": "Item by NAME replaces Item kept by NAME. This also changes relative distances.",
        "short_restored_distance": "Same short words. Supply original relative distances with a gap at the omitted word.",
        "constant_query": "Replace both final names by Ada. The answer key stays balanced. Both queries correct is impossible.",
        "distractor": "Change only the unqueried object to the target's other held-out neighbor. Check both answers against the original target.",
        "all_four": "A distinct story succeeds only when both names are answered correctly in both clause orders.",
        "all_four_source_weighted": "Same success reweighted by multiplicity among all original test rows.",
        "invariance": "Unchanged argmax, even if wrong. Use correctness and invariance together.",
    }
    results = []
    for seed in SEEDS:
        for kind in KINDS:
            result = score(kind, seed, data)
            results.append(result)
            print(kind, seed, "all four", *(round(result[c]["all_four"], 4)
                  for c in ("original", "short", "short_restored_distance", "constant_query")),
                  "distractor both", round(result["distractor"]["both_correct"], 4), flush=True)
    report = dict(exploratory=True, source_rows=len(data["source_index"]),
                  distinct_stories=len(data["target"])//4, queries_per_condition=len(data["target"]),
                  definitions=definitions, control_script_sha256=digest(Path(__file__)),
                  summary=summarize(results), results=results)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "stress.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
