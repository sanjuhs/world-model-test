"""Synthetic viewer checks. No files, corpora or trained checkpoints needed."""

import json
import unittest
from unittest.mock import patch

import torch

from ..progression import ProgressiveLM
from . import layer_reference as ref


class ReferenceTest(unittest.TestCase):
    def test_synthetic_models(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            pack = dict(prompts=torch.randint(0, 4096, (64, 26, 2, 6)).tolist(),
                        models=[dict(seed=s, period=p) for s in ref.SEEDS
                                for p in ("before", "after")])
            records = [dict(arm="B", trained=True, seed=s) for s in ref.SEEDS]
            nets = [ProgressiveLM("B", 64, 8).eval() for _ in range(6)]
        with patch.object(ref.lesson_eval, "inputs", return_value=(None, None, records)), \
                patch.object(ref.number_lessons, "inputs", return_value=object()) as cached, \
                patch.object(ref.lesson_eval, "start_and_finish", side_effect=[
                    nets[i:i+2] for i in (0, 2, 4)
                ]):
            rows = ref.build(pack)
        cached.assert_called_once()
        self.assertEqual(len(rows), 14)
        json.dumps(rows, allow_nan=False)
        for idx, row in enumerate(rows[:6]):
            self.assertEqual(row["model"], idx)
            self.assertIsNone(row["edit"])
            self.assertEqual(len(row["layers"]), 8)
            with torch.no_grad():
                expected = nets[idx](torch.tensor([row["ids"]]))[0, -1]
            torch.testing.assert_close(torch.tensor(row["layers"][-1]["logits"]), expected,
                                       rtol=1e-5, atol=2e-5)
            for layer in row["layers"]:
                for name, shape in dict(h=(6, 128), attention=(2, 6, 6), state=(6, 64),
                                        z=(6, 128), logits=(4096,)).items():
                    self.assertEqual(torch.tensor(layer[name]).shape, shape)
        for depth, row in enumerate(rows[6:]):
            edit = row["edit"]
            self.assertEqual(edit["layer"], depth)
            source = rows[row["model"]]
            self.assertEqual(row["ids"], source["ids"])
            self.assertEqual(row["layers"][:depth], source["layers"][:depth])
            clean = source["layers"][depth]
            changed = row["layers"][depth]
            for name in ("attention", "z"):
                self.assertEqual(clean[name], changed[name])
            h = torch.tensor(clean["h"])
            h[edit["position"], edit["unit"]] *= edit["scale"]
            self.assertEqual(h.tolist(), changed["h"])
            self.assertNotEqual(clean["state"], changed["state"])


if __name__ == "__main__":
    unittest.main()
