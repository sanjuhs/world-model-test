"""Fixed 2x2 update experiment. Use only the existing train and validation data."""
import argparse
import fcntl
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch

from . import hill_lm, network as n, progression as p
from .network import rms, unit

OUT = p.RUNS / "residual64"
SEEDS = (101, 202, 303)
SETTINGS = {"both_C": (.25, True), "small_C": (.25, False), "divide_C": (1., True)}


def merge(u, update, divide):
    return rms(u / (1. + .35 * update) if divide else u + .35 * update)


class ResidualBlock(n.Block):
    def forward(self, x, ablate=None, no_attention=False):
        assert not self.training and self.cp and self.positive
        b, t, d = x.shape

        def heads(v):
            return v.view(b, t, self.heads, d // self.heads).transpose(1, 2)

        q = unit(heads(x @ self.q))
        scores = 12. * (q @ q.transpose(-2, -1))
        logits = scores + 4. * self.bias[:, self.distance[:t, :t]]
        a = logits.exp() * self.mask[:t, :t]
        a = a / a.sum(-1, keepdim=True)
        mixed = (a @ heads(x)).transpose(1, 2).reshape(b, t, d)
        att = rms((mixed @ self.vo) @ self.vo.T)
        u = rms(x + (0. if no_attention else self.scale) * att)
        z = u @ self.up
        h = z if ablate is None else z * ablate
        y = merge(u, rms(h @ self.up.T), self.divide)
        return y, (h, a, att, y, u, z)


class ResidualLM(p.ProgressiveLM):
    def __init__(self, arm, dim, layers):
        with patch.object(n, "Block", ResidualBlock):
            super().__init__("C", dim, layers)
        self.arm = arm
        self._configure()

    def _configure(self):
        for layer in self.layers:
            assert isinstance(layer, ResidualBlock)
            layer.scale, layer.divide = SETTINGS[self.arm]
            layer.eval()

    def grow(self):
        with patch.object(p, "Block", ResidualBlock):
            result = super().grow()
        self._configure()
        return result


def sources():
    paths = [Path(__file__), p.ROOT / "RESIDUAL.md", p.ROOT / "hill_lm.py",
             p.ROOT / "tied_primary.py", p.ROOT / "network.py", p.ROOT / "progression.py",
             p.DATA / "manifest.json"]
    return {path.name: hill_lm.digest(path) for path in paths}


def train(deadline, threads):
    torch.set_num_threads(threads)
    (OUT / "checks").mkdir(exist_ok=True, parents=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = sources()
        record = OUT / "sources.json"
        if record.exists():
            if json.loads(record.read_text()) != hashes:
                raise RuntimeError("Source changed. Keep prior results intact.")
        else:
            p.write_json(record, hashes)
        # Use the same trainer and the same forward-range audit as the gate experiment.
        # Overrides are confined to this offline Python process.
        with patch.object(p, "ProgressiveLM", ResidualLM), patch.object(hill_lm, "HillLM", ResidualLM), \
                patch.object(hill_lm, "OUT", OUT):
            for seed in SEEDS:
                cfg = argparse.Namespace(kinds=list(SETTINGS), seeds=[seed], stages=4, limit=None,
                    width=64, fixed_depth=0, threads=threads, batch=24, lr=.003, final_only=False,
                    tag=OUT.name, deadline=deadline)
                for stage in range(1, 5):
                    if time.time() >= deadline:
                        return
                    data = p.dataset(stage, "train")
                    val = p.dataset(stage, "val")
                    for arm in SETTINGS:
                        if time.time() >= deadline:
                            return
                        if sources() != hashes:
                            raise RuntimeError("Source changed during training")
                        p.train_one(cfg, arm, seed, stage, data, val, OUT)
                        hill_lm.replay(arm, seed, stage, val)
        print("Residual queue complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deadline", required=True, type=int)
    cli.add_argument("--threads", type=int, default=3)
    args = cli.parse_args()
    train(args.deadline, args.threads)
