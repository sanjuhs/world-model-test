"""Offline replay of fixed-depth checkpoints. Requires torch and local full results."""
import hashlib
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer
from experiments.models import ModelConfig, ConstrainedEarlyExitTransformer

ROOT = Path(__file__).resolve().parents[1] / 'results_colab_full'
CKPT = ROOT / 'checkpoints'


@torch.inference_mode()
def replay():
    summary = json.loads((ROOT / 'exp2_matrix_results.json').read_text())
    ref = json.loads((CKPT / 'eval_bundle_snapshot.json').read_text())
    tok = Tokenizer.from_file(str(CKPT / 'tokenizer.json'))
    assert hashlib.sha256(tok.to_str().encode()).hexdigest()[:16] == ref['tokenizer_sha256']
    stream = []
    for line in ref['val_general_texts']:
        stream.extend(tok.encode(line).ids)
        stream.append(tok.token_to_id('<eos>'))
    width = summary['config']['seq_len']
    n = min((len(stream)-1)//width, 32*summary['config']['batch_size']) * width
    ids = torch.tensor(stream[:n+1])
    report = dict(validation_targets=n, torch_version=str(torch.__version__), variants={})
    for variant, result in summary['variants'].items():
        raw = torch.load(CKPT/f'{variant}.pt', map_location='cpu', weights_only=True)
        assert all(raw[k] == ref[k] == summary['config'][k] for k in ('tokenizer_sha256','bundle_sha256'))
        cfg = ModelConfig(**raw['config'])
        model = ConstrainedEarlyExitTransformer(cfg).eval()
        model.load_state_dict(raw['state_dict'], strict=True)
        assert cfg.variant == variant and sum(p.numel() for p in model.parameters()) == result['param_count']
        assert all(torch.isfinite(p).all() for p in model.parameters())
        upper, zero_v, vo_norm, margin = [], [], [], []
        if model.non_negative_stream:
            assert all(p.min().item()>=0 for p in model.parameters())
            for i, layer in enumerate(model.blocks, 1):
                if variant=='strictly_positive':
                    w = layer.mlp.up_proj.weight.T
                    if layer.attn.v_proj.weight.count_nonzero().item() == 0:
                        zero_v.append(i)
                else:
                    w = layer.mlp.B
                    vo_norm.append(layer.attn.vo_factor.double().norm().item())
                # ||x / rms(x)||_2 <= sqrt(d), including the epsilon in RMSNorm.
                norm = (w.double()*layer.norm2.weight.double()[:, None]).norm(dim=0)
                gap = layer.mlp.tau.double() - math.sqrt(cfg.d_model)*norm
                upper.append(int((gap>0).sum()))
                margin.extend(gap[gap>0].tolist())
        fires = torch.zeros(cfg.n_layers, cfg.d_ff, dtype=torch.int64)
        updates = torch.zeros(cfg.n_layers, dtype=torch.float64)
        inputs = torch.zeros_like(updates)
        def hook(i):
            def record(block, args, out):
                updates[i] += (out[0]-args[0]).double().square().sum()
                inputs[i] += args[0].double().square().sum()
            return record
        for i, layer in enumerate(model.blocks):
            layer.register_forward_hook(hook(i))
        nll = 0.
        for x,y in zip(ids[:-1].view(-1,width).split(16),ids[1:].view(-1,width).split(16)):
            out = model(x,return_mlp_acts=True)
            nll += torch.nn.functional.cross_entropy(out['logits'].flatten(0,1),y.flatten(), reduction='sum').item()
            for i,h in enumerate(out['mlp_acts']):
                fires[i] += (h>1e-6).sum((0,1))
        ppl = math.exp(nll/n)
        targets = [json.loads(line) for line in (ROOT/f'exp2_predictions_{variant}.jsonl').read_text().splitlines()]
        unique = {r['prompt']:r for r in targets}
        assert all((r['expected'],r['correct'])==(unique[r['prompt']]['expected'],unique[r['prompt']]['correct']) for r in targets)
        info = dict(units_per_layer=cfg.d_ff, total_units=cfg.n_layers*cfg.d_ff,
                    unreachable_by_bound=upper or None, unreachable_total=sum(upper) if upper else None,
                    smallest_positive_gap=min(margin, default=None),
                    zero_value_matrices=zero_v, cp_value_factor_norm=vo_norm,
                    never_fired_on_validation=(fires==0).sum(dim=1).tolist(),
                    firing_rate_by_layer=(fires.double().mean(dim=1)/n).tolist(),
                    relative_block_update=(updates/inputs).sqrt().tolist(),
                    validation_perplexity=ppl, reported_perplexity=result['per_layer_val_ppl'][-1],
                    correct=sum(r['correct'][-1] for r in targets), prompts=len(targets),
                    unique_correct=sum(r['correct'][-1] for r in unique.values()), unique_prompts=len(unique))
        report['variants'][variant] = info
        assert abs(ppl-info['reported_perplexity']) < 0.05, info
    return report


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(replay(), indent=2))
