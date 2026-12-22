"""Read-only checks for the explorer. No artifact is written."""
import base64
import json
import math
import struct
import unittest

import torch

from positive_lab.explorer import export


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.payload = export.build()

    def test_size_matrices_hashes_and_masks(self):
        report, models = export._load()
        compact = json.dumps(self.payload, separators=(",", ":"), allow_nan=False).encode()
        self.assertLessEqual(len(compact), 650_000)
        payload = json.loads(compact)
        self.assertEqual(payload["qualified"], report["summary"]["dense_projected"]["8"]["repeated"]["qualified"])
        self.assertEqual(len(payload["qualified"]), 9)
        self.assertEqual(len(models), 10)
        for m, (net, r) in zip(payload["models"], models, strict=True):
            self.assertEqual(m["sha256"], r["checkpoint_sha256"])
            for key in export.MATRICES:
                raw = base64.b64decode(m[key], validate=True)
                decoded = torch.tensor(struct.unpack("<2976f", raw)).reshape(62, 48)
                self.assertTrue(torch.equal(decoded, getattr(net, key).detach().T))
            for key in ("strength", "priority"):
                self.assertTrue(torch.equal(torch.tensor(m[key]), getattr(net, key).detach()))
            indexed = {(x["token"], str(x["k"])): x for x in r["nouns"]}
            for token, bank in zip(payload["nouns"], m["masks"], strict=True):
                for size in ("4", "8"):
                    for key in ("selected", "control"):
                        self.assertEqual(bank[size][key], indexed[token, size][key])

    def test_scene_choice_and_paired_edit(self):
        report, _ = export._load()
        _, rows, swaps = export._data(report)
        self.assertEqual(len(self.payload["scenes"]), 25)
        for n, scene in zip(self.payload["nouns"], self.payload["scenes"], strict=True):
            j = next(i for i in range(0, len(rows), 6) if rows[i][1] == n)
            self.assertEqual(scene["index"], j)
            self.assertEqual(scene["ids"], list(rows[j][0]))
            self.assertEqual(scene["swap"], list(swaps[j][0]))
            self.assertEqual(scene["noun"], n)
            a, b = scene["ids"], scene["swap"]
            self.assertEqual(scene["query"], len(a)-1)
            self.assertEqual(a[scene["objects"][0]], n)
            self.assertEqual(a[-1], a[scene["owners"][0]])
            self.assertEqual([i for i in range(len(a)) if a[i] != b[i]], scene["owners"][:2])
            self.assertEqual(a[scene["owners"][0]], b[scene["owners"][1]])
            self.assertEqual(a[scene["owners"][1]], b[scene["owners"][0]])

    def test_all_reference_rows_and_original_query_identity(self):
        rows = export.generate_tests(self.payload)
        count = 0
        for j, scene in enumerate(self.payload["scenes"]):
            for key in ("ids", "swap"):
                for k in scene["owners"]:
                    target = list(scene[key])
                    target[scene["query"]] = scene["ids"][k]
                    for i, m in enumerate(self.payload["models"]):
                        bank = m["masks"][j]
                        expected = [[]] + [bank[size][which] for size in ("4","8") for which in ("selected","control")]
                        for removed in expected:
                            idx, ids, coords, scores, attention, before = next(rows)
                            self.assertEqual((idx,ids,coords), (i,target,removed))
                            self.assertEqual((len(scores),len(attention),len(before)),(62,len(ids),48))
                            self.assertTrue(all(math.isfinite(x) for x in scores+attention+before))
                            self.assertAlmostEqual(sum(attention), 1., places=5)
                            self.assertEqual(attention[-1], 0.)
                            if not removed:
                                original = attention, before
                            self.assertEqual((attention, before), original)
                            count += 1
        self.assertEqual(count,7500)
        self.assertIsNone(next(rows,None))


if __name__ == "__main__":
    unittest.main()
