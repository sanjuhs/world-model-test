"""Synthetic lesson grids and random models only. No study models or prompts."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import number_lessons as nl


def grid():
    rows = np.zeros((40,16,2,6),dtype=np.int64)
    rows[...,0] = nl.BOS
    rows[...,1] = 4
    rows[...,2] = np.arange(5,85).reshape(40,1,2)
    rows[...,3] = np.arange(8).repeat(2)[None,:,None]+90
    rows[...,4] = 100
    rows[...,5] = np.arange(16)[None,:,None]+110
    return rows, list(range(40)), list(range(16)), (160,161), None


def fake_data():
    with patch.object(nl.agreement,"build",side_effect=grid):
        return nl.lessons()


def tiny_batches():
    deck = fake_data()
    return nl.Lessons(deck.x,deck.y,deck.order[:1,:1,:2],"fake","order")


class NumberLessonsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_order_targets_and_quartets(self):
        deck = fake_data()
        self.assertEqual(deck,fake_data())
        self.assertEqual(deck.data_sha256,fake_data().data_sha256)
        self.assertEqual(deck.order_sha256,fake_data().order_sha256)
        rng = np.random.default_rng(191227)
        self.assertEqual(deck.order.shape,(4,40,8))
        self.assertEqual(deck.y.tolist(),[[160,161,160,161]]*320)
        self.assertEqual(deck.x.shape,(320,4,6))
        for epoch in deck.order:
            self.assertEqual(epoch.flatten().tolist(),rng.permutation(320).tolist())
            self.assertEqual(epoch.flatten().sort().values.tolist(),list(range(320)))
        for j,group in enumerate(deck.x):
            first = 5 + (j//8)*2
            other = 110 + (j%8)*2
            self.assertEqual(group[:,2].tolist(),[first,first+1,first,first+1])
            self.assertEqual(group[:,5].tolist(),[other,other,other+1,other+1])
        self.assertEqual(deck.x[deck.order[0,0]].flatten(0,1).shape,(32,6))

    def test_bad_grid_or_identity_rejected(self):
        for index in ((0,0,0,0),(3,1,1,2),(29,5,0,3),(39,15,1,5)):
            src = grid()
            src[0][index] += 1
            with patch.object(nl.agreement,"build",return_value=src), self.assertRaises(ValueError):
                nl.lessons()
        with self.assertRaises(ValueError):
            nl.key("B",101,"trained")

    def test_step_matches_last_position_adamw_and_all_position_calibration(self):
        deck = tiny_batches()
        ids = deck.x[deck.order[0,0]].flatten(0,1)
        gold = deck.y[deck.order[0,0]].flatten()
        for arm in ("A","C","signed","B"):
            with self.subTest(arm=arm):
                torch.manual_seed(73)
                net = nl.p.ProgressiveLM(arm,8,1).eval()
                ref = deepcopy(net).train()
                opt = torch.optim.AdamW(ref.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01)
                states,traces = ref.encode(ids)
                loss = F.cross_entropy(ref.logits(states[-1][:,-1]),gold)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ref.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                ref.constrain()
                ref.step_threshold(traces,torch.ones_like(ids,dtype=torch.bool))
                with patch.object(net,"logits",wraps=net.logits) as read, \
                     patch.object(net,"step_threshold",wraps=net.step_threshold) as calibrate:
                    self.assertEqual(nl.fit(net,deck,float("inf")),[loss.item()])
                    read.assert_called_once()
                    self.assertEqual(read.call_args.args[0].shape,(8,8))
                    self.assertEqual(calibrate.call_count,int(arm in ("A","C")))
                for name,value in ref.state_dict().items():
                    self.assertTrue(torch.equal(net.state_dict()[name],value),name)
                self.assertFalse(net.training)
                self.assertTrue(torch.all(net.gain==1))
                self.assertEqual(net.layers[0].calibrated.item(),arm in ("A","C"))

    def test_deadline_precedes_update(self):
        net = nl.p.ProgressiveLM("B",8,1).eval()
        before = nl.ae.fingerprint(net)
        with self.assertRaises(TimeoutError):
            nl.fit(net,tiny_batches(),0)
        self.assertEqual(nl.ae.fingerprint(net),before)

    def test_source_keys_are_relative_paths(self):
        sources = {"curriculum/agreement.py":"inputs","positive_lab/agreement_eval.py":"reader"}
        with patch.object(nl.ae,"verify_sources",return_value=(sources,{("B",101):"source"})), \
             patch.object(nl.ae,"digest",return_value="sha"), patch.object(nl.agreement,"build",side_effect=grid):
            hashes,_,_ = nl.inputs()
        self.assertTrue(all("/" in path and not Path(path).is_absolute() for path in hashes))
        self.assertIn("positive_lab/NUMBER_LESSONS.md",hashes)
        self.assertIn("positive_lab/number_lessons.py",hashes)
        self.assertIn("corpus_v1/data/train_4.bin",hashes)
        self.assertEqual(hashes["positive_lab/runs/growing64/B_101_s4.pt"],"source")

    def test_atomic_resume_hashes_and_load(self):
        # Only a random state is serialized. The trainer and the checkpoint loader
        # for the study are both replaced here.
        def random_model(arm,seed,sha):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                return nl.p.ProgressiveLM(arm,64,8).eval()
        ctx = ({"positive_lab/number_lessons.py":"fixture"},{("B",101):"test_sha"},fake_data())
        with TemporaryDirectory() as tmp, patch.object(nl,"OUT",Path(tmp)), \
             patch.object(nl,"inputs",return_value=ctx), patch.object(nl.ae,"model",side_effect=random_model) as create:
            net, meta = nl._start("B",101,False,ctx)
            create.assert_called_with("B",101,None)
            self.assertIsNone(meta["start_checkpoint_sha256"])
            net, meta = nl._start("B",101,True,ctx)
            create.assert_called_with("B",101,"test_sha")
            self.assertFalse(nl._saved(net,meta))
            with torch.no_grad():
                net.temperature.fill_(1.25)
            new = nl.ae.fingerprint(net)
            nl._save(net,meta,[8.,7.,6.,5.])
            saved = nl.OUT/"B_101_trained.pt"
            log = saved.with_suffix(".json")
            rec = json.loads(log.read_text())
            self.assertEqual(rec["checkpoint_sha256"],nl.ae.digest(saved))
            self.assertEqual(rec["state_sha256"],new)
            self.assertEqual(rec["epoch_loss"],[8.,7.,6.,5.])
            self.assertEqual(rec["steps"],160)
            self.assertNotEqual(rec["start_state_sha256"],new)
            for move_tmp in (True,False):
                log.replace(saved.with_suffix(".pending"))
                if move_tmp:
                    saved.replace(saved.with_suffix(".tmp"))
                self.assertTrue(nl._saved(net,meta))
                self.assertTrue(log.exists() and saved.exists())
            loaded = nl.load("B",101,True)
            self.assertFalse(loaded.training)
            self.assertEqual(nl.ae.fingerprint(loaded),new)
            with patch.object(nl,"inputs",side_effect=AssertionError("Unexpected input reread")):
                cached = nl.load("B",101,True,cohort=ctx)
                self.assertEqual(nl.ae.fingerprint(cached),new)
                with self.assertRaises(ValueError):
                    nl.load("B",101,True,cohort=({},ctx[1],ctx[2]))
            with self.assertRaises(ValueError):
                nl._saved(net,dict(meta,order_sha256="wrong"))
            with self.assertRaises(ValueError):
                nl._save(net,meta,[0.]*4)
            log.write_text(json.dumps(dict(rec,epoch_loss=[0.]*4)))
            with self.assertRaises(ValueError):
                nl.load("B",101,True)
            log.write_text(json.dumps(rec))
            saved.write_bytes(saved.read_bytes()+b"changed")
            with self.assertRaises(ValueError):
                nl.load("B",101,True)


if __name__ == "__main__":
    unittest.main()
