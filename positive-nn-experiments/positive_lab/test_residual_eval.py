"""In-memory residual scoring checks, no trained models or actual examples."""
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import residual_eval as ev


def language(ce=4.):
    metrics = dict(tokens=3, correct=1, nll=3*ce)
    stages = {str(i):ev.fe.summary([dict(prose=metrics, exercises=metrics)]) for i in ev.fe.STAGES}
    return dict(stages=stages, aggregate=ev.fe.summary(list(stages.values())))


def cohort(deltas=(-.01,-.02,-.12)):
    rows = []
    for arm in ev.ARMS:
        for i,seed in enumerate(ev.SEEDS):
            change = {"both_C":deltas[i],"small_C":-.11,"divide_C":.07}.get(arm,0.)
            ce = 4. + i + change
            rows.append(dict(model=dict(model=arm,seed=seed,recorded_stage4_ce=ce),
                             scores=dict(frozen=True,language=language(ce),
                                qa=dict(all=dict(n=4,hits=2,exact=.5,groups=2,group_hits=0,group_exact=0.)),
                                activity=dict(silent=1,low_sd=2,units=8))))
    return rows


class ResidualEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_nine_and_all_thirty_six_required(self):
        seen = []
        def present(path):
            seen.append(path)
            return True
        with patch.object(Path,"is_file",present):
            self.assertEqual(len(ev.required()),9)
        audits = [q for q in seen if q.parent.name == "checks"]
        self.assertEqual(len(audits),36)
        for missing in (audits[0],ev.lm.OUT/"divide_C_303_s4.pt",ev.lm.OUT/"sources.json"):
            with patch.object(Path,"is_file",lambda p:p!=missing), patch.object(ev,"context") as ctx:
                with self.assertRaises(ev.fe.Locked):
                    ev.required()
                ctx.assert_not_called()

    def test_bad_audit_values_or_identity_rejected(self):
        audit = dict(arm="small_C",seed=101,stage=2,rows=48,
                     forward={k:dict(low=0.,high=1.,calls=4) for k in ("matmul","exp","sqrt","square","div")})
        ev.check_ranges(audit,"small_C",101,2)
        with self.assertRaises(ev.fe.Locked):
            ev.check_ranges(audit,"small_C",202,2)
        audit["forward"]["matmul"]["low"]=-.001
        with self.assertRaises(ev.fe.Locked):
            ev.check_ranges(audit,"small_C",101,2)

    def test_phase_settings_and_hashes(self):
        cfg = dict(limit=None,tag="residual64",width=64,stages=4,fixed_depth=0,batch=24,
                   lr=.003,final_only=False,seeds=[101],kinds=list(ev.NEW))
        manifest = dict(parts={"train_2":{"tokens":99},"val_2":{"tokens":7}})
        hashes = {k:"ok" for k in ("network.py","progression.py","manifest.json")}
        rec = dict(kind="both_C",seed=101,stage=2,width=64,depth=4,parameters=656385,settings=cfg,
                   steps=1712,history=[dict(tokens=99,step=1712)],targets=99,
                   validation=dict(targets=7,layers=[{}]*4),sha256=hashes)
        def verify(r):
            ev.check_stage(r,manifest,dict(training_sources=hashes),"both_C",101,2)
        verify(rec)
        for changed in (dict(steps=1), dict(settings=dict(cfg,final_only=True)),
                        dict(sha256=dict(hashes,**{"network.py":"changed"}))):
            with self.assertRaises(ev.fe.Locked):
                verify(dict(rec,**changed))

    def test_new_state_and_all_four_replays(self):
        root = Path("synthetic")
        cfg = dict(limit=None,tag="residual64",width=64,stages=4,fixed_depth=0,batch=24,
                   lr=.003,final_only=False,seeds=[101],kinds=list(ev.NEW))
        manifest = dict(parts={f"{split}_{s}":{"tokens":42} for s in ev.fe.STAGES for split in ("train","val")})
        hashes = {k:"ok" for k in ("network.py","progression.py","manifest.json")}
        files = {root/"sources.json":json.dumps(hashes).encode()}
        digest = lambda p: hashlib.sha256(files[p]).hexdigest()
        for s,step in enumerate(ev.STEPS,1):
            meta = root/f"both_C_101_s{s}.json"
            path = meta.with_suffix(".pt")
            ident = dict(kind="both_C",seed=101,stage=s,width=64,depth=2*s)
            if s == 4:
                raw = io.BytesIO()
                weights = ev.lm.ResidualLM("both_C",64,8).state_dict()
                torch.save(dict(**ident,weights=weights),raw)
                files[path] = raw.getvalue()
            else:
                files[path] = path.name.encode()
            rec = dict(**ident,parameters=524289+s*66048,settings=cfg,elapsed=1,
                       steps=step,history=[dict(tokens=42,step=step)],targets=42,
                       validation=dict(targets=42,layers=[{"ce":4.1}]*(2*s)),sha256=hashes)
            files[meta] = json.dumps(rec).encode()
            audit = dict(arm="both_C",seed=101,stage=s,rows=48,record=digest(meta),checkpoint=digest(path),
                         forward={k:dict(low=0.,high=1.,calls=4) for k in ("matmul","exp","sqrt","square","div")})
            files[root/"checks"/meta.name] = json.dumps(audit).encode()
        args = (path,"both_C",101,manifest,dict(training_sources=hashes))
        with patch.object(Path,"is_file",lambda p:p in files), patch.object(ev.fe,"sha",side_effect=digest), \
             patch.object(Path,"read_bytes",lambda p:files[p]), patch.object(Path,"read_text",lambda p:files[p].decode()):
            net,m = ev.load_new(*args)
            self.assertFalse(net.training)
            self.assertEqual(m["training_seconds"],4)
            self.assertEqual(m["recorded_stage4_ce"],4.1)
            self.assertEqual(len(m["stage_sha256"]),9)
            files[root/"both_C_101_s2.pt"] = b"stale"
            with self.assertRaises(ev.fe.Locked):
                ev.load_new(*args)

    def test_input_hashes_never_request_other_splits(self):
        read = []
        def digest(path):
            read.append(path.name)
            return "ok"
        files = ["tokenizer.json"] + [f"{s}_{i}.{ext}" for s in ("val","train")
                                        for i in ev.fe.STAGES for ext in ("jsonl","bin")]
        with patch.object(ev.fe,"sha",side_effect=digest), patch.object(ev.lm,"sources",return_value={}), \
             patch.object(Path,"read_text",return_value="{}"):
            ctx = ev.context({"sha256":dict.fromkeys(files,"ok")},"manifest")
        self.assertEqual(set(ctx["train_sha256"]) | set(ctx["validation"]["data_sha256"]),set(files))
        self.assertFalse(any(k.startswith("test_") for k in read))

    def test_reference_reuse_checks_hashes_without_rescoring(self):
        ref = [r for r in cohort() if r["model"]["model"] in ev.REFERENCES]
        payload = {}
        for r in ref:
            m = r["model"]
            arm,seed = m["model"],m["seed"]
            m.update(group=ev.he.tag(arm),checkpoint_sha256="ok",
                     stage_sha256={f"{arm}_{seed}_s{i}.json":"ok" for i in ev.fe.STAGES})
            payload[f"{arm}_{seed}_s4.json"] = json.dumps(dict(validation=dict(layers=[{"ce":m["recorded_stage4_ce"]}])))
        raw = json.dumps(dict(inputs={"split":"val"},checkpoints=ref)).encode()
        ctx = dict(validation={"split":"val"},hill_summary_sha256=hashlib.sha256(raw).hexdigest())
        with patch.object(Path,"read_bytes",return_value=raw), \
             patch.object(Path,"read_text",lambda p:payload[p.name]), \
             patch.object(ev.fe,"sha",return_value="ok") as sha, patch.object(ev.he,"measure") as score:
            self.assertEqual(len(ev.references(ctx)),6)
            sha.return_value="changed"
            with self.assertRaises(ev.fe.Locked):
                ev.references(ctx)
            score.assert_not_called()

    def test_paired_means_and_thresholds(self):
        records = list(reversed(cohort()))
        means,changes,interaction = ev.aggregate(records)
        self.assertAlmostEqual(means["both_C"]["stage4_ce"],4.95)
        self.assertAlmostEqual(means["linear_C"]["stage4_ce"],5.)
        self.assertAlmostEqual(means["linear_C"]["all_ppl"],sum(math.exp(i) for i in (4.,5.,6.))/3)
        self.assertEqual(len(changes),5)
        self.assertAlmostEqual(changes[1]["mean"],-.11)
        self.assertAlmostEqual(changes[2]["mean"],.07)
        self.assertAlmostEqual(interaction["mean"],-.01)
        self.assertTrue(ev.decision(changes)["met"])
        for deltas in ((-.2,0.,-.1),(-.2,.01,-.1),(-.01,-.01,-.01)):
            self.assertFalse(ev.decision(ev.aggregate(cohort(deltas))[1])["met"])
        with self.assertRaises(ev.fe.Locked):
            ev.aggregate(records[:-1]+[records[0]])
        md = ev.markdown(dict(primary=ev.decision(changes),means=means,comparisons=changes,
                              interaction=interaction,checkpoints=records,bigram=language()))
        self.assertIn("Bigram",md)
        self.assertIn("both_C | 303",md)
        for section in md.split("\n\n"):
            if section.startswith("|"):
                self.assertEqual(len({s.count("|") for s in section.splitlines()}),1)

    def test_training_counts_and_scored_positions(self):
        def training(stage,split,**kw):
            self.assertEqual(split,"train")
            return [(np.array([[2,4,0]]),np.array([[4,3,-100]]))]
        batch = (torch.tensor([[2,4,0]]),torch.tensor([[4,3,-100]]),torch.tensor([True,False]))
        ctor = ev.fe.Counts
        with patch.object(ev.loader,"batches",side_effect=training), \
             patch.object(ev.fe,"Counts",side_effect=lambda v:ctor(v,vocab=8)) as build:
            scores = ev.bigram({i:[batch] for i in ev.fe.STAGES},dict(totals=dict(train=dict(tokens=8))))
            build.assert_called_once()
        self.assertEqual(scores["aggregate"]["all"]["tokens"],8)
        self.assertEqual(scores["aggregate"]["prose"]["tokens"],4)
        self.assertEqual(scores["aggregate"]["exercises"]["tokens"],4)
        expected = (4+10*(4+.5)/(8+.5*8))/(4+10)
        self.assertAlmostEqual(scores["aggregate"]["all"]["ce"],-math.log(expected))
        manifest = dict(parts={f"val_{i}":dict(tokens=2) for i in ev.fe.STAGES})
        ev.validate_language(scores,manifest)
        scores["aggregate"]["all"]["ppl"] += 1
        with self.assertRaises(ev.fe.Locked):
            ev.validate_language(scores,manifest)

    def test_cache_separates_seeds_and_sources(self):
        fn = Mock(return_value=dict(ok=True))
        with TemporaryDirectory() as tmp, patch.object(ev,"OUT",Path(tmp)):
            for h,seed in (("a",101),("a",101),("b",101),("b",202)):
                self.assertEqual(ev.cached(dict(source=h),dict(model="small_C",seed=seed),fn),dict(ok=True))
            self.assertEqual(fn.call_count,3)


if __name__ == "__main__":
    unittest.main()
