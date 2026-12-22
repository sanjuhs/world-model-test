"""Final-query attention and feedforward interventions on frozen tied models.

Run .venv/bin/python -B -m positive_lab.tied_mechanism from the project root.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import torch

from curriculum import binding
from . import mechanism as mech
from . import tied_primary as tied

OUT = mech.DEFAULT / "tied_mechanism"
SLOTS = mech.SLOTS
PREFIX = 2  # first "the", before either item
TOL = 5e-7


def movement(p, changed):
    delta = changed.double() - p.double()
    return delta.abs().sum(-1) / 2, delta.norm(dim=-1)


def divert(p, amount):
    """Move the requested mass out of the larger noun weight to one prefix token."""
    current = p[:, :, SLOTS]
    largest, i = current.max(-1)
    if amount.shape != largest.shape or (amount < 0).any() or (amount > largest + TOL).any():
        raise ValueError("Invalid attention shift")
    amount = amount.minimum(largest)
    result = p.clone()
    result[:, :, SLOTS] = current.scatter(-1, i[..., None], (largest - amount)[..., None])
    result[:, :, PREFIX] += amount
    return result


def blind_controls(p):
    """No labels or donors. Both conditions debit the same source by the same amount."""
    swap = p.clone()
    swap[:, :, SLOTS] = p[:, :, SLOTS[::-1]]
    amount = (p[:, :, SLOTS[0]] - p[:, :, SLOTS[1]]).abs()
    return swap, divert(p, amount)


def check_match(p, experiment, control):
    for changed in (experiment, control):
        assert torch.isfinite(changed).all() and (changed >= 0).all()
        torch.testing.assert_close(changed.sum(-1), p.sum(-1), rtol=0, atol=TOL)
    tv, l2 = movement(p, experiment)
    tv_control, l2_control = movement(p, control)
    gaps = dict(mass=float((tv-tv_control).abs().max()), l2=float((l2-l2_control).abs().max()))
    if max(gaps.values()) > TOL:
        raise ArithmeticError(f"Interventions were unequal {gaps}")
    return gaps


def score_attention(replay, weights):
    measures = mech.effects(replay.clean, replay.attention(weights), replay.data)
    tv, l2 = movement(replay.p, weights)
    # The same displacement on the simplex can move values by different amounts.
    mixed_delta = ((weights - replay.p).unsqueeze(-2) @ replay.values).flatten(1)
    out = mech.average(measures)
    out.update(attention_moved=float(tv.sum(1).mean()), mean_head_l2=float(l2.mean()),
               mean_mixed_l2=float(mixed_delta.norm(dim=-1).double().mean()),
               noun_mass=float(weights[:, :, SLOTS].double().sum((1, 2)).mean()))
    for metric, key in (("pair", "correct"), ("pair_reversed", "correct_to_foil")):
        out[metric] = float(measures[key].view(-1, 2).all(1).double().mean())
    return out


@torch.inference_mode()
def analyze(arm, seed, val, test):
    net, record, digest = tied.load(arm, seed)
    assert record["checkpoint_sha256"] == digest
    assert all(b.cp for b in net.layers)
    choice, masks = mech.select(mech.Replay(net, val))
    replay = mech.Replay(net, test)
    att = mech.attention_test(replay, choice["head"])
    mlp = mech.unit_test(replay, masks, net)
    saved = record["scores"]["test"][-1]
    for key, prior in (("correct", "accuracy"), ("pair", "pair")):
        assert abs(att["clean"][key] - saved[prior]) < 1e-6
    assert (test.ids[:, PREFIX] == binding.INDEX["the"]).all()
    # The unmodified prefix value is causal. Replace both later nouns as a check.
    altered = test.ids[:64].clone()
    altered[:, SLOTS] = binding.INDEX["Item"]
    _, traces = net(altered)
    prefix = traces[0][3][:, PREFIX].reshape(64, 2, -1)
    torch.testing.assert_close(prefix, replay.values[:64, :, PREFIX], atol=1e-6, rtol=0)
    p = replay.p
    donor = mech.exchange(p, test.flip, [0, 1])
    # Discard the direction of the donor transfer. Its magnitude can carry information.
    diverted = divert(p, movement(p, donor)[0].to(p.dtype))
    swap, blind = blind_controls(p)
    checks = dict(donor=check_match(p, donor, diverted), blind=check_match(p, swap, blind))
    for label, weights in (("both", donor), ("donor_divert", diverted),
                           ("blind_swap", swap), ("blind_divert", blind)):
        scores = score_attention(replay, weights)
        if label == "both":
            for metric in att[label]:
                assert abs(att[label][metric] - scores[metric]) < TOL
        att[label] = scores
    return dict(arm=arm, seed=seed, checkpoint_sha256=digest, selection=choice,
                attention=att, mlp=mlp, max_abs_replay_error=replay.check, max_match_errors=checks)


def aggregate(rows):
    def pool(records):
        return {k: mean(r[k] for r in records) for k, v in records[0].items() if isinstance(v, (int, float))}
    return dict(attention={k: pool([r["attention"][k] for r in rows]) for k in rows[0]["attention"]},
                mlp={k: pool([r["mlp"][k] for r in rows]) for k in ("answer", "foil", "absent")},
                specific_margin_drop=mean(r["mlp"]["specific_margin_drop"] for r in rows))


def run():
    raw = binding.make_data()
    val, test = (mech.Prompts(raw[s]) for s in ("val", "test"))
    pairs = lambda d: {tuple(sorted(t)) for t in d.ids[:, SLOTS].tolist()}
    assert len(pairs(val)) == len(pairs(test)) == 25 and not pairs(val) & pairs(test)
    rows, summary = [], {}
    for arm in tied.NEW:
        batch = [analyze(arm, seed, val, test) for seed in tied.SEEDS]
        rows.extend(batch)
        summary[arm] = aggregate(batch)
    source = [Path(__file__), Path(binding.__file__), Path(mech.__file__), Path(tied.__file__),
              mech.BASE/"network.py", mech.BASE/"tying.py", mech.BASE/"run.py"]
    return dict(exploratory=True, torch=str(torch.__version__), summary=summary, records=rows,
                seeds=tied.SEEDS, prefix_slot=PREFIX, noun_slots=SLOTS, units=mech.K,
                source_sha256={p.name: mech.sha(p) for p in source})


def markdown(report):
    rows, summary = report["records"], report["summary"]
    b = summary["tied_B"]["attention"]
    match_err = max(v for r in rows for pair in r["max_match_errors"].values() for v in pair.values())
    replay_err = max(v for r in rows for v in r["max_abs_replay_error"].values())
    lines = ["# Which item wins when attention moves?", "",
             f"**Tied B chose the other item {b['blind_swap']['foil']:.2%} of the time after an item-weight swap.** "
             f"Moving the same amount of attention from the same source to a word before either item produced "
             f"{b['blind_divert']['foil']:.2%} other-item predictions. Neither intervention used an answer key or another prompt. "
             "This isolates the importance of the destination in the final attention step.", "",
             "We froze [ten checkpoints](../tied_primary/README.md) from the fixed 14-token task. "
             "Each model sees the same 2,000 test prompts grouped into 1,000 owner swaps across 25 noun pairs. "
             "Rates average five seeds per architecture. All predictions use the full 50-word vocabulary. "
             "A reversed pair requires two initially correct answers to become two distractor predictions. "
             "All pairs count in the denominator.", "",
             "## Matched attention changes", "",
             "At the final query in block two, **swap** exchanges each head’s weights for noun positions 3 and 8. "
             "**Divert** removes the same amount from the higher-weighted noun and adds it to the first “the” at position 2. "
             "That position can encode the first owner but cannot see either noun. "
             "The model keeps all value vectors and earlier states fixed. We recompute the attention output and everything downstream.", "",
             "| Model | Operation | Correct | Distractor | Other word | Reversed pairs | Mass moved | Value change |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm, result in summary.items():
        for case, label in (("clean", "Clean"), ("blind_swap", "Swap"), ("blind_divert", "Divert"),
                            ("both", "Donor"), ("donor_divert", "Donor amount diverted"),
                            ("both_same_slot", "Same slot")):
            a = result["attention"][case]
            val = f"{a['mean_mixed_l2']:.3f}" if "mean_mixed_l2" in a else "–"
            lines.append(f"| {arm} | {label} | {a['correct']:.2%} | {a['foil']:.2%} | {a['unrelated']:.2%} | "
                         f"{a['pair_reversed']:.2%} | {a['attention_moved']:.4f} | {val} |")
    lines.extend(["", "Mass moved is half the absolute weight change summed across positions and both heads, with maximum 2. "
                  "We also matched Euclidean distance per head and prompt. "
                  f"The largest mismatch in either measure was {match_err:.2g}. "
                  "Diversion reduces total attention to nouns. Different recipients also give different changes to the concatenated value vector, "
                  "shown as mean Euclidean distance before output projection. The operation moves a matched amount of attention while leaving these effects free to differ.", "",
                  "The [original donor protocol](../mechanism/README.md) copies the relative noun weights from the paired owner-swapped prompt. "
                  "The donor carries information about the opposite answer. Its diversion control uses only the size of the transfer, "
                  "which could still carry information. Same slot uses a different queried owner with unchanged noun order and answer slot. "
                  "The direct swap and diversion above avoid these donor dependencies.", "",
                  "## Four units per noun", "",
                  "Validation prompts select the four of 240 final feedforward units with the largest standardized mean activation difference "
                  "when a noun is the answer versus the distractor. We silence each set after activation at the query. "
                  "Each test prompt receives the answer mask, the distractor mask and every one of the 23 unrelated masks. "
                  "Positive margin drop means the answer lost ground relative to the distractor in logits.", "",
                  "| Model | Answer drop | Distractor drop | Unrelated drop | Clean accuracy | Answer mask accuracy |",
                  "|---|---:|---:|---:|---:|---:|"])
    for arm, result in summary.items():
        m = result["mlp"]
        lines.append(f"| {arm} | {m['answer']['margin_drop']:.4f} | {m['foil']['margin_drop']:.4f} | "
                     f"{m['absent']['margin_drop']:.4f} | {result['attention']['clean']['correct']:.2%} | "
                     f"{m['answer']['correct']:.2%} |")
    lines.extend(["", "The masks change score margins while leaving most predictions correct. "
                  "Both architectures show strong attention steering. This evidence concerns item selection in a single template. "
                  "It leaves open how the model originally finds the owner and whether any individual unit is necessary.", "",
                  "## Every seed", "",
                  "Swap, divert and donor columns give distractor rates. The last column subtracts unrelated-mask margin drop from answer-mask drop.", "",
                  "| Model | Seed | Swap | Divert | Donor | Margin difference |",
                  "|---|---:|---:|---:|---:|---:|"])
    for r in rows:
        a = r["attention"]
        lines.append(f"| {r['arm']} | {r['seed']} | {a['blind_swap']['foil']:.2%} | {a['blind_divert']['foil']:.2%} | "
                     f"{a['both']['foil']:.2%} | {r['mlp']['specific_margin_drop']:.3f} |")
    lines.extend(["", f"Clean and masked replay checks gave a maximum absolute logit error of {replay_err:.2g}. "
                  "The JSON also contains the two single-head interventions, head selection on validation, noun-specific effects and source hashes.", "",
                  "Run from the project root with `.venv/bin/python -B -m positive_lab.tied_mechanism`.", "",
                  "[Script](../../tied_mechanism.py) · [Raw results](results.json)", ""])
    return "\n".join(lines)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    report = run()
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (OUT/"README.md").write_text(markdown(report))
    print(OUT/"README.md")


if __name__ == "__main__":
    main()
