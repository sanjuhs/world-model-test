"""Recompute the two BOS interventions and attention statistics on the original sample and 15 checkpoints."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import analyze_context as audit
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent


@torch.inference_mode()
def measure(net, batches):
    totals = defaultdict(float)
    for _, x, y, _, _ in batches:
        valid = y != audit.IGNORE
        start = (x[:, :1] == audit.BOS).expand_as(valid)[valid]
        losses = {}
        for mode in ("clean", "no_bos", "horizon_d4", "horizon_d4_plus_bos"):
            states, _ = audit.encode_with_intervention(net, x, mode=mode)
            logits = net.logits(states[-1][valid])
            losses[mode] = F.cross_entropy(logits, y[valid], reduction="none").double()
        for mode, reference in (("no_bos", "clean"), ("horizon_d4_plus_bos", "horizon_d4")):
            torch.testing.assert_close(losses[mode][~start], losses[reference][~start], atol=1e-5, rtol=1e-6)
        for group, include in (("initial", start), ("continuation", ~start)):
            totals[group] += int(include.sum())
            for mode, losses_by_target in losses.items():
                totals[group, mode] += float(losses_by_target[include].sum())
    out = {}
    for group in ("initial", "continuation", "all"):
        parts = [group] if group != "all" else ["initial", "continuation"]
        n = sum(totals[g] for g in parts)
        ce = {m: sum(totals[g, m] for g in parts) / n for m in losses}
        out[group] = dict(targets=int(n), ce=ce, delta={k: v - ce["clean"] for k, v in ce.items() if k != "clean"})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new --out path to preserve the existing report")
    torch.set_num_threads(1)
    archive = json.loads((HERE / "results.json").read_text())
    _, batches, _, _, meta = audit.load_validation_data(sample_per_stage=150)
    sample = meta["common_stratified_sample"]
    original = archive["data_audit"]["common_stratified_sample"]
    if any(sample[k] != value for k, value in original.items()) or len(archive["checkpoints"]) != 15:
        raise ValueError("Expected the archived validation sample and 15 checkpoints")
    output = dict(analysis_sha256=audit._sha256(Path(audit.__file__)), sample=sample, verified_sha256=meta["verified_sha256"], torch=str(torch.__version__),
                  checkpoints=[])
    for ck in archive["checkpoints"]:
        net, _, digest = audit.load_checkpoint(ck["tag"], ck["kind"], ck["seed"])
        if digest != ck["checkpoint_sha256"]:
            raise ValueError("Checkpoint SHA-256 mismatch")
        result = measure(net, batches)
        audit_rows = audit.run_sample_mechanistic_audit(net, batches)
        if abs(audit_rows["sample_final_ce"] - result["all"]["ce"]["clean"]) > 1e-5:
            raise ValueError("Clean baseline disagrees with instrumented forward pass")
        result["attention_p9"] = [layer["attn_p9_mean"] for layer in audit_rows["layers"]]
        for mode in ("clean", "horizon_d4"):
            if abs(result["all"]["ce"][mode] - ck["sample_counterfactuals"][mode]["ce_all"]) > 1e-5:
                raise ValueError(f"{mode} differs from historical baseline")
        row = dict(tag=ck["tag"], kind=ck["kind"], seed=ck["seed"], checkpoint_sha256=digest, **result)
        output["checkpoints"].append(row)
        print(row["tag"], row["kind"], row["seed"], result["all"]["delta"], flush=True)
    with args.out.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
