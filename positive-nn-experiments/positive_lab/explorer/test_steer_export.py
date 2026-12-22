"""Read-only checks against the archived name-boost study. No model inference."""
import base64
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from . import steer_export as se


class SteerExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(se.scope.Memory, "forward", side_effect=AssertionError("model inference")), \
             patch.object(se.steer, "run_model", side_effect=AssertionError("study inference")), \
             patch.object(se.steer, "read", side_effect=AssertionError("attention inference")):
            cls.bundle, cls.expected = se.build()
        cls.report, cls.models = se.export._load()
        cls.cases = se.scenes.cases()

    def test_payload_and_weights(self):
        payload = json.loads(json.dumps(self.bundle, allow_nan=False))
        self.assertEqual(set(payload), {"vocab","models","pairs","edits","stats"})
        self.assertEqual(payload["vocab"],list(se.scope.d.VOCAB))
        self.assertEqual(payload["edits"],list(se.steer.EDITS))
        self.assertEqual(len(payload["models"]),10)
        for (rule,seed), (net,row), model in zip(se.export.ORDER,self.models,payload["models"],strict=True):
            self.assertEqual((model["rule"],model["seed"],model["sha256"]),(rule,seed,row["checkpoint_sha256"]))
            self.assertEqual(set(model), {"rule","seed","sha256","key","value","read","strength","priority"})
            for key in se.export.MATRICES:
                weights = np.frombuffer(base64.b64decode(model[key],validate=True), dtype="<f4").reshape(62,48)
                np.testing.assert_array_equal(weights,getattr(net,key).detach().T.numpy())
            for key in ("strength","priority"):
                np.testing.assert_array_equal(model[key],getattr(net,key).detach().numpy())

    def test_all_pairs_and_assignments(self):
        self.assertEqual(len(self.bundle["pairs"]),500)
        for item, p in zip(self.bundle["pairs"], self.cases, strict=True):
            self.assertEqual(item,dict(vars(p),a=list(p.a),b=list(p.b)))
            self.assertEqual(sum(x != y for x,y in zip(item["a"],item["b"],strict=True)),2)
        broken = list(self.cases)
        broken[-1] = replace(broken[-1],other=broken[-1].absent)
        with self.assertRaises(ValueError):
            se._pairs(broken)

    def test_reference_ids_and_independent_counts(self):
        ids = np.array(json.loads(json.dumps(self.expected,allow_nan=False)))
        self.assertEqual(ids.shape,(10,9,500,2))
        with np.load(se.steer.OUT/"predictions.npz",allow_pickle=False) as f:
            np.testing.assert_array_equal(ids,f["predictions"][:10])
        for outputs, stats in zip(self.expected,self.bundle["stats"],strict=True):
            for edit, rows in zip(se.EDITS,outputs,strict=True):
                redirects = retained = targets = 0
                for clean, guess, pair in zip(outputs[0],rows,self.cases,strict=True):
                    gold = [pair.answer,pair.answer]
                    wanted = [pair.target_a,pair.target_b]
                    redirects += (clean == gold and guess == wanted)
                    retained += (guess == gold)
                    targets += (guess[0] == wanted[0]) + (guess[1] == wanted[1])
                self.assertEqual(stats[edit],dict(redirect=redirects,retained=retained,target_answers=targets))
        self.assertEqual([s["boost"]["redirect"] for s in self.bundle["stats"][:5]],[489,477,486,487,484])

    def test_stale_data_and_scores(self):
        with patch.object(se,"SCORER","stale"), self.assertRaises(ValueError):
            se._study()
        obj, data = se._study()
        def verify():
            se._verify_archive(data,self.cases,obj,self.report)
        data["prompts"][-1,0] += 1
        with self.assertRaisesRegex(ValueError,"prompts"):
            verify()
        data["prompts"][-1,0] -= 1
        obj["records"][0]["scores"]["boost"]["redirect"] -= 1
        with self.assertRaisesRegex(ValueError,"counts"):
            verify()
        obj["records"][0]["sha256"] = "stale"
        with self.assertRaisesRegex(ValueError,"hash"):
            verify()

    def test_changed_direction_or_displacement(self):
        obj, _ = se._study()
        net, _ = self.models[0]
        rec = obj["records"][0]
        batch = se.steer.inputs(self.cases)[2:]
        with patch.object(se.steer,"directions",side_effect=lambda key,n:key.T[:20].roll(1,0)), \
             self.assertRaisesRegex(ValueError,"edit mismatch"):
            se._edits(net,batch,rec)
        rec["displacement"]["rotate"] = 0.
        with self.assertRaisesRegex(ValueError,"displacement"):
            se._edits(net,batch,rec)


if __name__ == "__main__":
    unittest.main()
