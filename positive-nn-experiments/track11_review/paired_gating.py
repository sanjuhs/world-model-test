"""Independent fixed-dose native neuron check using reconstructed train/val inputs.
Run with --weights DIR from the positive-nn-experiments directory. All inputs are uint16.
"""
from paired_eval import OUT, model, read_tokens
import argparse
import random
import json

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from positive_lab.track11_eval import _build_masks

GENERAL = "general_edu"
TARGETS = ["domain_medicine", "domain_aerospace"]
ALL = [GENERAL, *TARGETS, "domain_astrophysics"]
K = 512


def blocks(root, split, name, count, index):
    path = root / (split + "_" + name + ".bin")
    data, spec = read_tokens(path)
    offsets = spec["offsets"]
    if len(offsets) != count or len(set(offsets)) != count:
        raise ValueError(f"Invalid review offsets: {path.name}")
    index[path.name] = spec
    return torch.from_numpy(np.stack([data[s:s+513] for s in offsets]).astype(np.int64))


def activation_stats(net, tokens, dev):
    # Same ranking statistic as track11_eval._score_train_neurons.
    sums, seconds = 0, 0
    for batch in tokens.split(8):
        _, acts = net.encode_partial(batch[:, :512].contiguous().to(dev), return_h=True)
        h = torch.stack([a.abs() for a in acts])
        sums = sums + h.sum((1, 2)).cpu()
        seconds = seconds + h.square().sum((1, 2)).cpu()
        del h, acts, _
    n = len(tokens) * 512
    mu = sums / n
    return mu, (seconds / n - mu.square()).clamp_min(1e-6)


def nll(net, tokens, dev, mask=None):
    out = []
    for b in tokens.split(8):
        state = net.encode_partial(b[:, :-1].contiguous().to(dev), mlp_masks=mask)[-1]
        logits = net.logits(state).float()
        loss = F.cross_entropy(logits.flatten(0, 1), b[:, 1:].reshape(-1).to(dev), reduction="none")
        out.extend(loss.reshape(len(b), 512).mean(1).cpu().tolist())
        del state, logits, loss
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite loss")
    return np.array(out)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--inputs", type=Path, required=True)
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.set_num_threads(4)
    index, results = {}, {}
    train = {s: blocks(args.inputs, "train", s, 64, index) for s in [GENERAL, *TARGETS]}
    val = {s: blocks(args.inputs, "val", s, 24, index) for s in ALL}
    report = dict(device=args.device, dose=K, split="val", inputs=index, models=results)
    for name, digest in json.loads((OUT / "weights.json").read_text()).items():
        if "v22" in name or "v23" in name:
            continue
        net = model(args.weights / (name + ".pt"), digest).to(dev)
        base = {s: nll(net, v, dev) for s, v in val.items()}
        record = dict(baseline_ppl={s: float(np.exp(x.mean())) for s, x in base.items()})
        results[name] = record
        mean, var = activation_stats(net, train[GENERAL], dev)
        width = mean.shape[1]
        widths = [width] * len(net.layers)
        for target in TARGETS:
            mt, _ = activation_stats(net, train[target], dev)
            scores = (mt - mean) / torch.sqrt(var + 1e-4)
            coords = [tuple(pair) for pair in ((mt + mean) > 1e-4).nonzero().tolist()]
            ranked = sorted(coords, key=lambda c: float(scores[c]), reverse=True)
            mask = _build_masks(ranked[:K], widths, dev)
            deltas = {s: nll(net, v, dev, mask) - base[s] for s, v in val.items()}
            effect = {s: float(x.mean()) for s, x in deltas.items()}
            ctrl = [v for s, v in effect.items() if s != target]
            rand = []
            for seed in range(3):
                sample = random.Random(8000 + seed * 97 + K).sample(coords, K)
                masked = nll(net, val[target], dev, _build_masks(sample, widths, dev))
                rand.append(float((masked - base[target]).mean()))
            row = dict(mean_delta=effect, collateral=float(np.mean(ctrl)), random_target=rand,
                       ratio=effect[target]/max(0.01, abs(float(np.mean(ctrl)))))
            record[target] = row
            print(name, target, row, flush=True)
            row["delta_by_window"] = {s: v.tolist() for s, v in deltas.items()}
            row["masked_layer_unit"] = ranked[:K]
        del net
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
