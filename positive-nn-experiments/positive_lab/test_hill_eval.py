"""In-memory random model tests. Only the QA fixture uses real validation rows."""
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from . import hill_eval as he, hill_lm


def tiny_batches():
    # Last token of the first row is padding. A middle token of the second
    # is repeated context, which also must not influence activity counts.
    x = torch.tensor([[2,4,5,0], [2,6,7,8]])
    y = torch.tensor([[4,5,3,-100], [6,-100,8,3]])
    prose = torch.tensor([True, True, True, False, False, False])
    return [(x,y,prose)]


def mock_records():
    records = []
    for arm in he.ARMS:
        for seed in he.SEEDS:
            ce = 4.0 + ({101:-.1, 202:.1, 303:0.0}[seed] if arm=='hill_C' else 0.)
            chapter = {key:dict(ce=ce, ppl=54., tokens=20) for key in ('all','prose','exercises')}
            scores = dict(language=dict(aggregate=chapter, stages={'4':chapter}),
                          qa=dict(all=dict(n=10, hits=2, groups=3, group_hits=0, exact=.2, group_exact=0.)),
                          activity=dict(units=10, silent=1, low_sd=2))
            records.append(dict(model=dict(model=arm, seed=seed, recorded_stage4_ce=ce, training_seconds=60),
                                scores=scores))
    return records


class HillEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_missing_new_final_blocks_all_scoring(self):
        def present(path):
            return path.name != 'linear_C_303_s4.pt'
        with patch.object(Path, 'is_file', present), patch.object(he, 'inputs') as inputs:
            with self.assertRaisesRegex(he.fe.Locked, 'linear_C_303'):
                he.evaluate()
            inputs.assert_not_called()

    def test_hashes_only_validation_and_code(self):
        reads = []
        def digest(path):
            reads.append(path.name)
            return 'h'
        files = ['tokenizer.json'] + [f'val_{s}.{ext}' for s in range(1,5) for ext in ('jsonl','bin')]
        with patch.object(he.fe, 'sha', side_effect=digest):
            ctx = he.inputs({'sha256':dict.fromkeys(files,'h')}, 'manifest')
        self.assertEqual(set(ctx['data_sha256']),set(files))
        self.assertFalse(any(name.startswith(('train_', 'test_')) for name in reads))

    def test_replay_hashes_guard_each_stage(self):
        # Mimic the full file layout in memory, supplying a tiny state dict to
        # keep the constructor and strict loading tests independent of real runs.
        ctor = hill_lm.HillLM
        net = ctor('hill_C',8,2)
        path = Path('synthetic/hill64/hill_C_101_s4.pt')
        files = {}
        manifest = {'parts':{}}
        for s in range(1,5):
            manifest['parts'][f'train_{s}'] = {'tokens':100}
            manifest['parts'][f'val_{s}'] = {'tokens':20}
            settings = dict(limit=None, tag='hill64', fixed_depth=0, width=64, final_only=False, batch=24)
            meta = dict(kind='hill_C',seed=101,stage=s,width=64,depth=2*s,settings=settings,
                        targets=100,history=[dict(tokens=100,step=2)],steps=2,
                        validation=dict(targets=20), sha256={'manifest.json':'ok'},
                        parameters=sum(p.numel() for p in net.parameters()))
            f = path.with_name(f'hill_C_101_s{s}.json')
            cp = f.with_suffix('.pt')
            files[f] = json.dumps(meta).encode()
            files[cp] = bytes([s])
            if s==4:
                buf = io.BytesIO()
                torch.save({**meta,'weights':net.state_dict()},buf)
                files[cp] = buf.getvalue()
            files[f.parent/'checks'/f.name] = json.dumps(dict(
                checkpoint=hashlib.sha256(files[cp]).hexdigest(),
                record=hashlib.sha256(files[f]).hexdigest())).encode()

        def load():
            return he.load_hill(path,'hill_C',101,manifest,dict(manifest_sha256='ok',source_sha256={}))

        with patch.object(Path,'is_file',lambda p:p in files), \
             patch.object(Path,'read_bytes',lambda p:files[p]), \
             patch.object(he.fe,'sha',side_effect=lambda p:hashlib.sha256(files[p]).hexdigest()), \
             patch.object(hill_lm,'HillLM',side_effect=lambda arm,d,l:ctor(arm,8,2)):
            restored, record = load()
            self.assertEqual(len(record['stage_sha256']),8)
            self.assertTrue(torch.equal(restored.embedding, net.embedding))
            for s in range(1,5):
                key = path.parent/'checks'/f'hill_C_101_s{s}.json'
                original = files[key]
                for field in ('record','checkpoint'):
                    files[key] = json.dumps({**json.loads(original), field:'wrong'}).encode()
                    with self.assertRaisesRegex(he.fe.Locked, 'replay hashes'):
                        load()
                files[key] = original

    def test_random_tiny_models_and_validation_qa(self):
        manifest = json.loads((he.loader.DATA/'manifest.json').read_text())
        group = []
        for r in he.qa.records('val',manifest):
            if r['task']=='identify_item' and (not group or r['group']==group[0]['group']):
                group.append(r)
                if len(group)==2:
                    break
        prepared = he.qa.prepare(group)
        batches = {i:tiny_batches() for i in range(1,5)}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            for arm in he.NEW:
                model = hill_lm.HillLM(arm,8,2).eval()
                for layer in model.layers:
                    layer.threshold.fill_(.5)
                he.validate_state(model, True)
                out = he.measure(model,batches,group,prepared)
                self.assertTrue(out['frozen'])
                self.assertEqual(out['activity']['positions'],6)
                self.assertEqual(out['qa']['all']['groups'],1)
                self.assertEqual(out['qa']['all']['n'],2)
                lm = out['language']['aggregate']
                self.assertEqual(lm['all']['tokens'],24)
                self.assertEqual(lm['prose']['tokens'],12)
                x,y,mask = batches[1][0]
                with torch.inference_mode():
                    keep = y != he.loader.IGNORE
                    loss = torch.nn.functional.cross_entropy(model(x)[keep],y[keep],reduction='none')
                self.assertAlmostEqual(lm['prose']['ce'],float(loss[mask].double().mean()),places=5)
                self.assertAlmostEqual(lm['exercises']['ce'],float(loss[~mask].double().mean()),places=5)
                json.dumps(out,allow_nan=False)

    def test_activity_masks_and_constant_nonzero(self):
        def encode(x):
            h = torch.tensor([[[0.,1.,0.], [0.,1.,2.], [0.,1.,3.], [10.,5.,2.]],
                              [[0.,1.,3.], [2.,2.,2.], [0.,1.,2.], [0.,1.,0.]]])
            return None, [(h,)]
        net = SimpleNamespace(layers=[SimpleNamespace(up=torch.empty(2,3))],encode=encode)
        act = he.activity(net,tiny_batches())
        self.assertEqual((act['units'], act['silent'], act['low_sd']), (3,1,2))

    def test_parameter_threshold_and_buffer_mutations_fail(self):
        for field in ('embedding','layers.0.threshold','layers.0.calibrated'):
            net = hill_lm.HillLM('hill_A',8,2).eval()
            with self.assertRaisesRegex(RuntimeError, 'changed during evaluation'):
                with torch.no_grad(), he.frozen(net):
                    x = net.state_dict()[field]
                    if x.dtype == torch.bool:
                        x.logical_not_()
                    else:
                        x.add_(.1)
        net.layers[0].threshold.fill_(-1)
        with self.assertRaisesRegex(ArithmeticError, 'Negative'):
            he.validate_state(net, True)

    def test_mean_changes_signs_and_fixed_threshold(self):
        records = mock_records()
        means, deltas = he.aggregate(records)
        self.assertEqual([(r['arm'],r['reference']) for r in deltas],list(he.COMPARISONS))
        self.assertEqual((deltas[0]['lower'],deltas[0]['tied'],deltas[0]['higher']),(1,1,1))
        self.assertAlmostEqual(deltas[0]['mean'],0.)
        self.assertFalse(he.decision(deltas)['met'])
        text = he.markdown(dict(checkpoints=records,means=means,comparisons=deltas,primary=he.decision(deltas)))
        self.assertIn('does not meet', text)
        self.assertIn('-0.100000 | +0.100000 | +0.000000', text)
        self.assertIn('hill_A | A', text)
        with self.assertRaises(ValueError):
            he.aggregate(records[:-1])
        for lower, avg, expected in [(2,-.12,False),(3,-.049,False),(3,-.05,True)]:
            self.assertEqual(he.decision([dict(arm='hill_C',reference='C',lower=lower,mean=avg)])['met'],expected)

    def test_cache_depends_on_model_and_inputs_without_disk_writes(self):
        saved = {}
        compute = Mock(return_value={'frozen':True})
        with patch.object(Path,'exists',lambda p:p in saved), patch.object(Path,'mkdir'), \
             patch.object(Path,'read_text',lambda p:json.dumps(saved[p])), \
             patch.object(he.p,'write_json',side_effect=lambda p,v:saved.update({p:v})):
            for context, checkpoint in [('a','1'),('a','1'),('a','2'),('b','2')]:
                meta = dict(model='hill_C',seed=101,checkpoint_sha256=checkpoint)
                self.assertEqual(he.cached(context,meta,compute),{'frozen':True})
        self.assertEqual(compute.call_count,3)


if __name__=='__main__':
    unittest.main()
