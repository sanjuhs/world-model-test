"""Compare all six checkpoint losses on the same general-education windows."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from positive_lab.track11_real_arch import build_t11_model, assert_strict_v2_nonneg

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent / "positive_lab/runs/track11"


def read_tokens(path):
    expected = json.loads((OUT / "gating_results.json").read_text())["inputs"][path.name]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected["sha256"]:
        raise ValueError(f"Unexpected review input: {path.name}")
    return np.frombuffer(raw, dtype="<u2"), expected


def model(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Incorrect checkpoint digest for {path.name}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    meta = ck["meta"]
    if meta != json.loads((RUNS / f"{path.stem}.json").read_text())["meta"]:
        raise ValueError(f"Checkpoint metadata mismatch: {path.name}")
    net, _ = build_t11_model(meta["arm"], seed=meta["seed"], vocab=meta["vocab"],
                             max_seq=meta.get("max_seq", 512), use_triton=False,
                             cr_cfg=meta.get("cr_cfg"))
    net.load_state_dict(ck["weights"])
    assert_strict_v2_nonneg(net)
    if not all(p.isfinite().all() for p in net.parameters()):
        raise ValueError(f"Nonfinite parameters: {path.name}")
    return net.eval()


def intervals(results):
    # Resample the same validation windows for every checkpoint, without resampling seeds.
    names = list(results)
    nll = np.array([results[k]["nll_by_window"] for k in names])
    indices = np.random.default_rng(31415).integers(nll.shape[1], size=(10000, nll.shape[1]))
    boot = nll[:, indices].mean(axis=2)
    for i, name in enumerate(names):
        for baseline in ("t11_swiglu_50m_s101", "t11_cleanrail2_sbipolar_boltz_50m_v22_s101"):
            if baseline not in results:
                continue
            b = names.index(baseline)
            change = 100 * np.expm1(nll[i].mean() - nll[b].mean())
            ci = np.percentile(100 * np.expm1(boot[i] - boot[b]), (2.5, 97.5))
            results[name]["vs_" + baseline] = dict(percent=float(change), interval95=ci.tolist())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest = json.loads((RUNS / "real_corpus_med250_manifest.json").read_text())
    val_sha = hashlib.sha256(args.validation.read_bytes()).hexdigest()
    if val_sha != manifest["shards"]["val_general_edu"]["sha256"]:
        raise ValueError("Expected the manifest's validation general_edu shard")
    arr = np.fromfile(args.validation, dtype="<u2")
    starts = sorted(random.Random(31415).sample(range(0, len(arr) - 512, 512), 128))
    x = torch.from_numpy(np.stack([arr[s:s+513] for s in starts]).astype(np.int64))
    models = {}
    data = dict(reviewed_commit="5d65c72214e63d3ac230866a0afad46b90ea8c58", device=args.device,
                torch=str(torch.__version__), numpy=str(np.__version__), dtype="float32",
                triton=False, split="val_general_edu", sha256=val_sha, seed=31415, starts=starts,
                windows=len(starts), context=512, batch_size=8, targets=512*len(starts), models=models)
    for name, digest in json.loads((OUT / "weights.json").read_text()).items():
        net = model(args.weights / (name + ".pt"), digest).to(args.device)
        means = []
        for batch in x.split(8):
            logits = net(batch[:, :-1].contiguous().to(args.device)).float()
            target = batch[:, 1:].contiguous().to(args.device)
            losses = F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none")
            means.extend(losses.reshape(len(batch), 512).mean(1).cpu().tolist())
            del logits, target, losses
        del net
        if not np.isfinite(means).all():
            raise ValueError(f"Nonfinite loss: {name}")
        models[name] = dict(ppl=float(np.exp(np.mean(means))), nll_by_window=means)
        intervals(models)
        print(name, models[name]["ppl"], models[name].get("vs_t11_swiglu_50m_s101"), flush=True)
    with args.output.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
