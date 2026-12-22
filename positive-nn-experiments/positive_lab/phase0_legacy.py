"""Recheck seven archived seed-101 decoders on the Phase 0 validation protocol.

Run from positive-nn-experiments with .venv/bin/python -B -m positive_lab.phase0_legacy.
The old networks, trained checkpoints, and archived evaluation files stay immutable.
"""
import json
from pathlib import Path

import torch

from . import final_exam as exam, progression as p
from .network import rms

OUT = p.RUNS / "phase0_legacy"
COHORT = (("growing64", "C"), ("growing64", "signed"), ("tied64", "tied_B"),
          ("mixed64", "C"), ("growing64", "A"), ("growing64", "B"),
          ("tied64", "tied_signed"))


class Legacy(torch.nn.Module):
    """Replace just the attention update, reusing the original MLP and normalization."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.dim, self.kind = net.dim, net.kind
        if net.training or not torch.all(net.gain == 1):
            raise ValueError("Expected a frozen model with fully active layers")

    @property
    def layers(self):
        return self.net.layers

    def logits(self, x):
        return self.net.logits(x)

    def encode(self, ids, means=None):
        if not means:
            return self.net.encode(ids)
        x = rms(self.net.embedding[ids])
        states, traces = [], []
        for index, block in enumerate(self.layers):
            if index in means:
                # The block uses rms(input + 0 * attention) in no_attention mode.
                # Supplying x + replacement thus leaves its residual and MLP intact.
                replacement = means[index].expand_as(x)
                x, trace = block(x + replacement, no_attention=True)
                trace = (trace[0], None, replacement, *trace[3:])
            else:
                x, trace = block(x)
            states.append(x)
            traces.append(trace)
        return states, traces

    def check_replay(self, ids):
        """Reinject actual updates as an identity control for the intervention."""
        states, traces = self.net.encode(ids)
        replay, _ = self.encode(ids, {i: t[2] for i, t in enumerate(traces) if i})
        torch.testing.assert_close(replay, states, rtol=0, atol=0)


def report(rows):
    lines = [
        "# Archived models on the Phase 0 checks", "",
        "Seed 101, width 64, eight layers, 10,001,748 training targets. "
        "All four v1 validation stages are pooled by scored token. "
        "PPL is perplexity. The last two columns show the change in cross-entropy "
        "in nats per target after replacing the indicated attention updates with "
        "layer-specific training means. Positive values indicate that replacement "
        "hurts predictions.", "",
        "| Schedule | Model | PPL | Prose PPL | L8 rank | L8 top energy | L2–8 VO ranks | ΔCE L2–8 | ΔCE L3–8 |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in rows:
        h = r["health"]
        vo = ", ".join(f"{v:.2f}" for v in h["vo_ranks"][1:])
        lines.append(f'| {r["group"]} | {r["model"]} | {h["ppl"]:.2f} | {h["prose_ppl"]:.2f} '
                     f'| {h["state_rank"]:.2f} | {h["state_top_energy"]:.1%} | {vo} '
                     f'| {h["delta_ce"]:+.4f} | {h["delta_ce_l3"]:+.4f} |')
    lines += ["", "Rank is the exponential entropy of normalized squared singular values. "
              "State geometry uses uncentered final hidden vectors. VO uses the full "
              "value-output product, including both tied factors where applicable. "
              "A low rank describes concentration. It cannot by itself identify a cause "
              "or establish that every attention output is constant.", "",
              "Replaying the original updates exactly recovers each layer on a training batch. "
              "The eight-token gains agree with the archived validation probes within 0.000001 nats. "
              "The original diagnostic did not specify its exact ablation sample or calibration data, "
              "so its numerical values can differ from this full validation check.", "",
              "[Results and provenance](results.json) · [Adapter](../../phase0_legacy.py) · "
              "[Validation methods](../../phase0_health.py)", ""]
    (OUT / "README.md").write_text("\n".join(lines))


@torch.inference_mode()
def main():
    from . import phase0_health as health

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest = p.DATA / "manifest.json"
    sources = [Path(__file__), Path(health.__file__), Path(exam.__file__), manifest,
               p.ROOT / "network.py", p.ROOT / "progression.py", p.ROOT / "tied_lm.py"]
    record = dict(sha256={s.name: exam.sha(s) for s in sources},
                  torch=str(torch.__version__), results=[])
    OUT.mkdir(exist_ok=True, parents=True)
    ids = next(iter(health.calibration_v1()))[0]
    for group, kind in COHORT:
        path = p.RUNS / group / f"{kind}_101_s4.pt"
        net, meta = exam.complete(path, json.loads(manifest.read_text()), exam.sha(manifest),
                                  primary=group == "growing64")
        model = Legacy(net).eval()
        model.check_replay(ids)
        ref = p.RUNS / "context_v2" / f"{group}_{path.stem}.json"
        old = json.loads(ref.read_text())
        if old["checkpoint_sha256"] != meta["checkpoint_sha256"]:
            raise ValueError(f"Changed checkpoint {path}")
        h = health.evaluate_v1(model, also_l3=True)
        suffix = old["suffix"]["8"]
        if (abs(h["gain8"] - suffix["total"]["gain"]) > 1e-6 or
                abs(h["prose_gain8"] - suffix["by_mode"]["lm"]["gain"]) > 1e-6):
            raise ValueError(f"Context probe mismatch for {path}")
        record["results"].append(dict(**meta, health=h, context_reference_sha256=exam.sha(ref)))
        print(group, kind, h["state_rank"], h["delta_ce"], h["delta_ce_l3"], flush=True)
    p.write_json(OUT / "results.json", record)
    report(record["results"])


if __name__ == "__main__":
    main()
