"""Read-only payload and PyTorch parity cases for the local word-unit explorer.

All positions and word IDs are zero-based. The model inputs are ID sequences
alone. Scene annotations and the aggregated noun results are for display.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import patch

import torch

from positive_lab import init_control as init, scope, word_units as units
from positive_lab.network import unit

NOUNS = tuple(units.NOUN_IDS)
SIZES = (4, 8)
ORDER = tuple((rule, seed) for rule in init.RULES for seed in init.SEEDS)
MATRICES = ("key", "value", "read")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _load():
    report = json.loads((init.OUT/"results.json").read_text())
    expected = {**init.training_sources(), "word_units.py": scope.digest(Path(units.__file__)),
                "init_control.py": scope.digest(Path(init.__file__))}
    check(report["sources"] == expected, "The source hashes no longer match the saved study")
    check(report["ring_seed"] == init.RING == 230503 and tuple(report["seeds"]) == init.SEEDS,
          "Unexpected partition or seed list")
    saved = init.unlock()  # Verifies every checkpoint and its training metadata.
    records = {(r["arm"], r["seed"]): r for r in report["records"]}
    check(len(records) == len(report["records"]) == 20, "Incomplete study")
    models = []
    for rule, seed in ORDER:
        arm = "dense_" + rule
        _, net, rec = saved[f"{arm}_{seed}"]
        row = records[arm, seed]
        check(rec["sha256"] == row["checkpoint_sha256"] and rec["initial_sha256"] == row["initial_sha256"],
              "Checkpoint and summary hashes disagree")
        check(net.scope == "sentence" and net.positive == (rule == "projected"), "Unexpected architecture")
        models.append((net, row))
    return report, models


def _data(report):
    old = {pair for src in (scope.d, scope.d.base) for pair, k in src.pairs().items() if k != "train"}
    with patch.object(scope.d, "PAIR_SEED", init.RING):
        rules = init.check_ring(old)
        val = list(scope.prior.pack(scope.d.cases(split="val")["brief3"], 128))
        test = scope.d.cases(split="test")
    check(init.audit_batches(val, "val", rules) == report["splits"]["validation"], "Validation IDs changed")
    # Hash the input IDs and labels to verify the exact split. No test scoring.
    packed = scope.prior.pack(test["brief3"], 128)
    check(init.audit_batches(packed, "test", rules) == report["splits"]["test"], "Test IDs changed")
    return val, test["brief3"], test["swap3"]


def _scenes(rows, swapped):
    """Use the first qualifying scene in canonical order, independent of predictions."""
    check(len(rows) == len(swapped) == 2700, "Incomplete three-owner cases")
    first, fallback = {}, {}
    for base in range(0, len(rows), 6):
        ids = rows[base][0]
        owners = [i for i, token in enumerate(ids[:-1]) if token < len(scope.d.NAMES)]
        objects = [i for i, token in enumerate(ids[:-1]) if token in NOUNS]
        check(len(owners) == len(objects) == 3 and owners[0] == 0, "Unexpected clause layout")
        check(owners[0] < objects[0] < owners[1] < objects[1] < owners[2] < objects[2], "Bad position order")
        query = len(ids) - 1
        for j in range(3):
            i = base + j
            (x, noun), (other, swapped_noun) = rows[i], swapped[i]
            check(x[:-1] == ids[:-1] and x[query] == x[owners[j]] and noun == x[objects[j]],
                  "Query and object mismatch")
            want = list(x)
            a, b = owners[:2]
            want[a], want[b] = want[b], want[a]
            check(want == list(other) and swapped_noun == x[objects[(1,0,2)[j]]], "Unexpected swap")
            scene = dict(noun=noun, ids=list(x), swap=list(other), owners=owners, objects=objects,
                         query=query, index=i)
            fallback.setdefault(noun, scene)
            if j == 0:
                first.setdefault(noun, scene)
    check(set(fallback) == set(NOUNS), "Missing nouns")
    return [first.get(n, fallback[n]) for n in NOUNS]


def _matrix(p):
    check(p.dtype == torch.float32 and p.shape == (48, 62), "Unexpected matrix format")
    buf = p.detach().T.contiguous().numpy().astype("<f4", copy=False).tobytes(order="C")
    return base64.b64encode(buf).decode("ascii")


def _masks(net, row, batches):
    # Recompute the ranking and disjoint one-to-one matches on validation only.
    read, _ = units.features(net, batches)
    labels = torch.cat([y for _, _, y in batches])
    selected = units.rank_masks(read, labels, sizes=SIZES)
    saved = {(r["token"], r["k"]): r for r in row["nouns"]}
    check(len(saved) == len(row["nouns"]) == len(selected) == 50, "Incomplete mask bank")
    result = {n: {} for n in NOUNS}
    for mask in selected:
        n, k = mask["token"], mask["k"]
        ref = saved[n, k]
        check(ref["noun"] == scope.d.VOCAB[n] and mask["validation_count"] == ref["validation_count"]
              and all(ref[key] == mask[key] for key in ("selected", "control")), "Validation mask mismatch")
        coords = ref["selected"] + ref["control"]
        check(len(set(coords)) == 2*k and min(coords) >= 0 and max(coords) < 48, "Invalid control coordinates")
        result[n][str(k)] = {key: list(ref[key]) for key in ("selected", "control")}
    return [result[n] for n in NOUNS]


def _qualified(report):
    records = [r for r in report["records"] if r["arm"] == "dense_projected"]
    counts = {n: 0 for n in NOUNS}
    for rec in records:
        for row in rec["nouns"]:
            if row["k"] == 8:
                passed = (units.selective(row["treatment"], row["matched"]) and
                          init.passes_floor(rec["clean"], row["treatment"]["target"]))
                check(passed == row["qualified"], "Qualification differs from source")
                counts[row["token"]] += int(passed)
    names = [scope.d.VOCAB[n] for n in NOUNS if counts[n] >= 4]
    expected = report["summary"]["dense_projected"]["8"]["repeated"]["qualified"]
    check(names == expected and len(names) == 9, "Unexpected repeated-word result")
    return names


def build():
    """Return JSON-compatible data. Base64 matrices are little-endian float32 [62,48]."""
    torch.set_num_threads(1)
    report, models = _load()
    val, rows, swapped = _data(report)
    payload = dict(vocab=list(scope.d.VOCAB), nouns=list(NOUNS), qualified=_qualified(report),
                   scenes=_scenes(rows, swapped), models=[])
    for (rule, seed), (net, row) in zip(ORDER, models, strict=True):
        payload["models"].append(dict(rule=rule, seed=seed, sha256=row["checkpoint_sha256"],
            **{name:_matrix(getattr(net, name)) for name in MATRICES},
            strength=net.strength.detach().tolist(), priority=net.priority.detach().tolist(),
            masks=_masks(net, row, val)))
    check(len(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()) <= 650_000,
          "Payload exceeds size budget")
    return payload


@torch.inference_mode()
def _reference(net, ids, masks):
    x = torch.tensor([ids], dtype=torch.long)
    clean, attention = net(x, torch.tensor([len(ids)]))
    read = (net.value.T[x]*attention.unsqueeze(-1)).sum(1)
    masked = read.expand(len(masks), -1).clone()
    for i, coords in enumerate(masks):
        masked[i, coords] = 0.
    scores = 18.*(unit(masked) @ net.read)
    torch.testing.assert_close(scores[0], clean[0], rtol=1e-5, atol=5e-6)
    scores[0] = clean[0]
    return scores.tolist(), attention[0].tolist(), read[0].tolist()


def generate_tests(payload):
    """Yield [model_index, IDs, coordinates, logits, attention, original_read].

    For each featured noun, query the same three names on both assignments.
    Masks always refer to the featured noun, even when the query changes.
    """
    torch.set_num_threads(1)
    _, models = _load()
    check(payload["nouns"] == list(NOUNS) and len(payload["scenes"]) == 25, "Wrong noun alignment")
    for (rule, seed), (_, row), model in zip(ORDER, models, payload["models"], strict=True):
        check((model["rule"], model["seed"], model["sha256"]) == (rule, seed, row["checkpoint_sha256"]),
              "Wrong reference checkpoint")
    for j, scene in enumerate(payload["scenes"]):
        check(scene["noun"] == NOUNS[j], "Incorrect scene order")
        names = [scene["ids"][pos] for pos in scene["owners"]]
        for order in ("ids", "swap"):
            for name in names:
                ids = list(scene[order])
                ids[scene["query"]] = name
                for i, (net, _) in enumerate(models):
                    bank = payload["models"][i]["masks"][j]
                    masks = [[]] + [bank[str(k)][key] for k in SIZES for key in ("selected", "control")]
                    logits, attention, read = _reference(net, ids, masks)
                    for indices, scores in zip(masks, logits, strict=True):
                        yield [i, ids.copy(), list(indices), scores, attention.copy(), read.copy()]
