"""Validation-selected causal interventions on the frozen primary48 checkpoints.

From the project root, run .venv/bin/python -B -m positive_lab.mechanism.
No optimizer, new datasets or external services are needed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean

import torch

from curriculum.binding import INDEX, NOUNS, VOCAB, make_data
from .network import Tiny, rms, unit
from .run import BASE, DEFAULT, tensors

PRIMARY = DEFAULT / "primary48"
OUT = DEFAULT / "mechanism"
KINDS = ("signed", "A", "B", "C")
SEEDS = (17, 29, 41, 53, 67)
SLOTS = [3, 8]
K = 4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Prompts:
    def __init__(self, rows):
        self.ids, self.y, self.foil = tensors(rows)
        self.rows = torch.arange(len(rows))
        self.flip = self.rows ^ 1
        self.nouns = torch.tensor([INDEX[w] for w in NOUNS])
        self.is_y = self.nouns[:, None] == self.y
        self.is_foil = self.nouns[:, None] == self.foil
        assert (self.is_y.sum(1) == 80).all() and (self.is_foil.sum(1) == 80).all()
        assert (self.ids[self.flip][:, [0, 5]] == self.ids[:, [5, 0]]).all()
        assert (self.ids[self.flip][:, [3, 8, 13]] == self.ids[:, [3, 8, 13]]).all()
        assert ((self.ids[:, 0] == self.ids[:, 13]) == (self.ids[:, 3] == self.y)).all()
        # A control permutation rotates query names within identical ordered
        # items and answer position. Each row is used as a donor exactly once.
        groups = {}
        for i, (a, b, name) in enumerate(self.ids[:, [3, 8, 13]].tolist()):
            groups.setdefault((a, b, int(self.y[i])), []).append((name, i))
        self.same = torch.empty_like(self.rows)
        for g in groups.values():
            assert len({name for name, _ in g}) == len(g) == 20
            idx = torch.tensor([i for _, i in sorted(g)])
            self.same[idx] = idx.roll(1)
        assert self.same.sort().values.equal(self.rows)
        assert (self.ids[self.same, 13] != self.ids[:, 13]).all()
        assert self.y[self.same].equal(self.y)

    def margin(self, scores):
        return scores[..., self.rows, self.y] - scores[..., self.rows, self.foil]


def exchange(p, donors, heads, slots=SLOTS):
    """Copy only a conditional allocation. Both slot mass and other edges stay fixed."""
    changed = p.clone()
    for h in heads:
        target = p[:, h, slots]
        source = target[donors]
        changed[:, h, slots] = source / source.sum(-1, True) * target.sum(-1, True)
    torch.testing.assert_close(changed.sum(-1), p.sum(-1), rtol=0, atol=5e-7)
    return changed


class Replay:
    """Replay only the last token in block two. Earlier representations are fixed."""

    def __init__(self, model, prompts):
        self.data = prompts
        self.block = model.layers[-1]
        self.read = unit(model.read.T).T
        outputs, traces = model(prompts.ids)
        self.clean = outputs[-1]
        self.h, a, _, _, self.u, _ = traces[-1]
        self.h, self.u = self.h[:, -1], self.u[:, -1]
        self.p = a[:, :, -1]
        x = traces[-2][3]
        self.query = x[:, -1]
        v = x if self.block.cp else x @ self.block.v
        self.values = v.reshape(*x.shape[:2], self.block.heads, -1).transpose(1, 2)
        self.check = {}
        for name, result in (("attention", self.attention(self.p)),
                             ("mlp", self.decode(self.u, self.h))):
            torch.testing.assert_close(result, self.clean, atol=5e-5, rtol=0)
            self.check[name] = float((result - self.clean).abs().max())

    def decode(self, u, h):
        b = self.block
        out = h @ (b.up.T if b.cp else b.down)
        state = rms(u + .35 * rms(out))
        return 18. * (unit(state) @ self.read)

    def attention(self, p):
        b = self.block
        mixed = (p.unsqueeze(-2) @ self.values).reshape(len(p), -1)
        delta = (mixed @ b.vo) @ b.vo.T if b.cp else mixed @ b.o
        u = rms(self.query + rms(delta))
        z = u @ b.up
        if b.kind in ("A", "C"):
            h = torch.relu(z - b.threshold)
        elif b.kind == "B":
            groups = z.reshape(len(p), -1, 8).square()
            h = (groups / (.5 + groups.sum(-1, keepdim=True))).reshape_as(z)
        else:
            h = torch.relu(z)
        return self.decode(u, h)


def select(val):
    """Select a head and fixed-size sets of units using only validation prompts."""
    d = val.data
    effects = []
    for head in (0, 1):
        scores = val.attention(exchange(val.p, d.flip, [head]))
        effects.append(float((d.margin(val.clean) - d.margin(scores)).mean()))
    head = max(range(2), key=effects.__getitem__)
    # Each noun is equally often the answer and foil, in matched pairs.
    contrast = (d.is_y.float() - d.is_foil.float()) @ val.h / d.is_y.sum(1, True)
    std = val.h.std(0, correction=0)
    effect = contrast / std.clamp_min(1e-6)
    effect[:, std < 1e-6] = -torch.inf
    which = torch.argsort(effect, dim=1, descending=True, stable=True)[:, :K]
    selected = effect.gather(1, which)
    assert torch.isfinite(selected).all()
    masks = torch.ones_like(contrast).scatter_(1, which, 0.)
    return dict(head=head, val_margin_drop=effects, units={
        w: dict(indices=idx, standardized_contrast=values)
        for w, idx, values in zip(NOUNS, which.tolist(), selected.tolist())
    }), masks


def effects(clean, changed, d):
    """One vector per metric. May be batched over all possible unit masks."""
    pred = changed.argmax(-1)
    good = pred == d.y
    bad = pred == d.foil
    old_good = clean.argmax(-1) == d.y
    result = dict(correct=good, foil=bad, unrelated=~(good | bad),
                  correct_to_foil=old_good & bad, correct_to_unrelated=old_good & ~(good | bad),
                  margin=d.margin(changed), margin_drop=d.margin(clean) - d.margin(changed),
                  answer_logit_drop=clean[d.rows, d.y] - changed[..., d.rows, d.y],
                  foil_logit_drop=clean[d.rows, d.foil] - changed[..., d.rows, d.foil])
    return {k: v.double() for k, v in result.items()}


def average(rows, mask=None):
    return {k: float((v if mask is None else v[mask]).mean()) for k, v in rows.items()}


def attention_test(test, head):
    d, p = test.data, test.p
    out = {}
    for name, donor, heads, slots in (
        ("clean", None, [], SLOTS),
        ("selected", d.flip, [head], SLOTS),
        ("other", d.flip, [1 - head], SLOTS),
        ("both", d.flip, [0, 1], SLOTS),
        ("same_slot", d.same, [head], SLOTS),
        ("both_same_slot", d.same, [0, 1], SLOTS),
        ("owners", d.flip, [head], [0, 5]),
        ("both_owners", d.flip, [0, 1], [0, 5]),
    ):
        patched = exchange(p, donor, heads, slots)
        scores = test.attention(patched) if heads else test.clean
        metrics = effects(test.clean, scores, d)
        paired = lambda k: float(metrics[k].view(-1, 2).all(1).double().mean())
        out[name] = dict(**average(metrics), pair=paired("correct"),
                         pair_reversed=paired("correct_to_foil"),
                         attention_moved=float((p - patched).abs().sum((1, 2)).mean() / 2))
    return out


def unit_test(test, masks, model):
    # Feeding one mask to Tiny.forward must agree with our batched last-token replay.
    changed = test.decode(test.u, test.h[None] * masks[:, None])
    direct = model(test.data.ids[:64], masks=[None, masks[0]])[0][-1]
    torch.testing.assert_close(direct, changed[0, :64], atol=5e-5, rtol=0)
    test.check["masked"] = float((direct - changed[0, :64]).abs().max())
    d = test.data
    metrics = effects(test.clean, changed, d)
    out = {}
    for name, rows in (("answer", d.is_y), ("foil", d.is_foil),
                       ("absent", ~(d.is_y | d.is_foil))):
        # Every prompt contributes once per named condition and 23 times for
        # the absent condition. Every mask receives identical overall weight.
        assert rows.sum(0).unique().numel() == rows.sum(1).unique().numel() == 1
        out[name] = dict(**average(metrics, rows), masks_x_prompts=int(rows.sum()),
                         by_noun={w: average({k: v[i] for k, v in metrics.items()}, rows[i])
                                  for i, w in enumerate(NOUNS)})
    out["specific_margin_drop"] = out["answer"]["margin_drop"] - out["absent"]["margin_drop"]
    out["specific_nouns"] = sum(out["answer"]["by_noun"][w]["margin_drop"] >
                                out["absent"]["by_noun"][w]["margin_drop"] for w in NOUNS)
    return out


@torch.inference_mode()
def analyze(kind, seed, val, test):
    path = PRIMARY / f"{kind}_{seed}.pt"
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert raw["kind"] == kind and raw["dim"] == 48 and raw["layers"] == 2 and raw["vocab"] == VOCAB
    model = Tiny(kind, len(VOCAB), dim=48, layers=2)
    model.load_state_dict(raw["state_dict"])
    model.eval()
    choice, masks = select(Replay(model, val))
    replay = Replay(model, test)
    att = attention_test(replay, choice["head"])
    mlp = unit_test(replay, masks, model)
    record = json.loads(path.with_suffix(".json").read_text())
    assert record["kind"] == kind and record["seed"] == seed
    for src in (BASE / "network.py", BASE.parent / "curriculum/binding.py"):
        assert sha(src) == record["source_sha256"][src.name]
    for key, ref in [("correct", "accuracy"), ("pair", "pair")]:
        assert abs(att["clean"][key] - record["scores"]["test"][-1][ref]) < 1e-6
    return dict(kind=kind, seed=seed, sha256=sha(path), selection=choice,
                attention=att, mlp=mlp, max_abs_replay_error=replay.check)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    data = make_data()
    val, test = Prompts(data["val"]), Prompts(data["test"])
    pairs = lambda d: {tuple(sorted(t)) for t in d.ids[:, SLOTS].tolist()}
    assert len(pairs(val)) == len(pairs(test)) == 25 and not pairs(val) & pairs(test)
    results = []
    for kind in KINDS:
        for seed in SEEDS:
            run = analyze(kind, seed, val, test)
            results.append(run)
            print(kind, seed, *(round(run["attention"][a]["correct"], 3) for a in
                                ("clean", "selected", "both", "same_slot")),
                  round(run["mlp"]["specific_margin_drop"], 3), flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    report = dict(torch=str(torch.__version__), units_per_noun=K, runs=results,
                  source_sha256={p.name: sha(p) for p in
                    (Path(__file__), BASE/"network.py", BASE/"run.py", BASE.parent/"curriculum/binding.py")})
    (OUT/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (OUT/"README.md").write_text(markdown(results))


def markdown(runs):
    def avg(batch, *keys):
        values = []
        for run in batch:
            for key in keys:
                run = run[key]
            values.append(run)
        return mean(values)

    def summary(condition, keys):
        return [f"{avg(batch, condition, *key):.2%}" for key in keys]

    def row(*fields):
        return "| " + " | ".join(str(f) for f in fields) + " |"

    text = ["""# What makes the model choose the other item?

The owner swap changes two names while both items and the question stay in place. We ran two interventions on the [20 frozen primary models](../primary48). The first tests which item receives attention. The second tests whether a small group of units helps a specific item win. This exploratory analysis uses the existing [paired benchmark](../../../curriculum/binding.py) and [primary protocol](../../PROTOCOL.md).

## Change only the allocation of attention

For each prompt, take its partner with the owners exchanged. At the final query in block two, copy the partner’s **relative split** of attention between noun slots 3 and 8. Each head keeps its original combined weight on those slots. The earlier states, value vectors, other edges and all parameters stay fixed. Recompute the final query’s attention output, feedforward network and 50-way prediction.

We first choose the head with the larger mean drop in answer-minus-distractor logit margin on validation. We apply the same intervention to each head separately and then to both. The **same-slot control** borrows the split from a different queried owner with the same ordered nouns and same answer slot. Each donor is used once, rotating the 20 query names within each group. The **owner control** transfers the partner’s allocation between name slots 0 and 5 instead. Both controls in the table act on both heads.

All percentages in the first table average five seeds equally, including stalls. Each seed sees 2,000 prompts. Accuracy columns use unrestricted top predictions. Reversal requires both prompts of a group to start correct and both to end on their distractors. Its denominator is all 1,000 groups per seed.

| Model | Clean accuracy | Selected head accuracy | Other head accuracy | Both heads accuracy | Both choose distractor¹ | Both choose unrelated¹ | Groups reversed | Same-slot accuracy | Owner control accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"""]
    for kind in KINDS:
        batch = [r for r in runs if r["kind"] == kind]
        text.append(row(kind, *summary("attention", [
            ("clean", "correct"), ("selected", "correct"), ("other", "correct"),
            ("both", "correct"), ("both", "foil"), ("both", "unrelated"),
            ("both", "pair_reversed"), ("both_same_slot", "correct"), ("both_owners", "correct")])))
    c = [r for r in runs if r["kind"] == "C"]
    count = lambda condition, metric: sum(round(2000*r["attention"][condition][metric]) for r in c)
    text.append(f"""
¹ These are individual prediction rates after patching both heads. An unrelated prediction is any of the other 48 tokens.

Across C’s five seeds, **{count('both', 'foil'):,} of 10,000 predictions chose the distractor** after patching both heads. The model started with {count('clean', 'correct'):,} correct and had {count('both_same_slot', 'correct'):,} correct under the same-slot control. These are repeated evaluations of the same 2,000 prompts. The allocation can steer which item wins on this template. The patch uses a real prompt with the opposite answer, so the intervention itself supplies information about that answer. The result leaves open how the model first located the owner.

Perturbation sizes differ. For C the summed attention mass moved across both heads averaged {avg(c,'attention','both','attention_moved'):.3f} out of 2 in the swap, {avg(c,'attention','both_same_slot','attention_moved'):.3f} in the same-slot control and {avg(c,'attention','both_owners','attention_moved'):.3f} in the owner control. Each head’s contribution is half the absolute change summed across its edges. Small control effects can reflect small edits. A model can also use information already in its values or residual stream.

## Silence four feedforward units at the query

For every noun separately, rank final-block units by the difference in mean activity when that noun is the answer versus the distractor, divided by the unit’s overall validation standard deviation. Each condition has 80 validation prompts. Exclude standard deviations below 0.000001 and select the four largest contrasts. For B, silence units after divisive competition. For all models apply the mask immediately before the feedforward output projection. Recompute the residual normalization and readout.

Apply every noun’s mask to every test prompt. Each prompt contributes one answer mask, one distractor mask and all 23 masks for nouns absent from that prompt. The three conditions have **the same distribution of masks and prompts**. The control preserves unit identities and ablation counts in aggregate. Sets may overlap and activation magnitudes can differ. The four units represent 4 of 96 in signed, A and B and 4 of 240 in C.

Margin drop equals the clean answer-minus-distractor logit gap minus the intervened gap. A positive drop weakens the answer relative to the distractor. Specificity is the answer-mask drop minus the absent-mask drop.

| Model | Answer drop | Distractor drop | Absent drop | Specificity | Answer mask accuracy | Distractor mask accuracy | Absent mask accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for kind in KINDS:
        batch = [r for r in runs if r["kind"] == kind]
        keys = ("answer", "foil", "absent")
        text.append(row(kind, *(f"{avg(batch, 'mlp', k, 'margin_drop'):.3f}" for k in keys),
                        f"{avg(batch, 'mlp', 'specific_margin_drop'):.3f}",
                        *summary("mlp", [(k, "correct") for k in keys])))
    text.append(f"""
For C the answer mask lowered the answer logit by {avg(c,'mlp','answer','answer_logit_drop'):.3f} and raised the distractor logit by {-avg(c,'mlp','answer','foil_logit_drop'):.3f} on average. Accuracy remained {avg(c,'mlp','answer','correct'):.2%}. The units influence the score gap. Correct predictions survive the intervention at almost the same rate. These results give limited evidence for a necessary, dedicated concept unit. The readout and normalization can contribute to the change.

## Every seed

Head IDs start at zero. Positive nouns counts the nouns whose own mask hurts the margin more when that noun is the answer than when it is absent. Each noun has only two held-out partners. These counts are descriptive and the observations share words and checkpoints.

| Model | Seed | Head | Clean accuracy | Both heads accuracy | Groups reversed | Same-slot accuracy | MLP specificity | Positive nouns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for run in runs:
        a, m = run["attention"], run["mlp"]
        text.append(row(run["kind"], run["seed"], run["selection"]["head"],
                        f"{a['clean']['correct']:.2%}", f"{a['both']['correct']:.2%}",
                        f"{a['both']['pair_reversed']:.2%}", f"{a['both_same_slot']['correct']:.2%}",
                        f"{m['specific_margin_drop']:.3f}", f"{m['specific_nouns']}/25"))
    maxerr = max(max(r["max_abs_replay_error"].values()) for r in runs)
    text.append(f"""
## Reproduce and audit

Run this command in the project root with the primary checkpoints present.

```sh
OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -B -m positive_lab.mechanism
```

[Source](../../mechanism.py) · [Raw results](results.json)

Selection uses only validation, with 25 different noun pairs from the 25 test pairs. Test labels identify the scoring conditions. The experiment makes no training updates. The script checks donor alignment, mask balance, recorded clean accuracy and paired accuracy. It compares unmodified attention and feedforward replays with ordinary inference and checks one masked replay per checkpoint against a direct masked forward pass on 64 prompts. Maximum absolute logit discrepancy across these checks was {maxerr:.3g}.

The JSON records model and source hashes, validation rankings for the selected units, both head effects on validation, per-seed controls and per-noun mask outcomes. All rates use the full indicated denominator. The fixed vocabulary, sentence pattern and noun positions limit what this can say about transfer to a new setting.
""")
    return "\n".join(text)


if __name__ == "__main__":
    main()
