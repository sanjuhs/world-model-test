"""Read-only frequency baselines for the archived, fixed-depth pilot."""
import json
import math
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer


def compare(root):
    results = json.loads((root / 'exp2_matrix_results.json').read_text())
    cfg = results['config']
    cache = root / 'exp2_cache'
    suffix = f"v5_s{cfg['seed']}_m{cfg['max_stories']}_v{cfg['vocab_size']}.json"
    tok = Tokenizer.from_file(str(cache / ('bpe_' + suffix)))
    bundle = json.loads((cache / ('bundle_' + suffix)).read_text())
    assert all(cfg[k] == bundle[k] for k in ('tokenizer_sha256', 'bundle_sha256'))
    vocab, eos, window = tok.get_vocab_size(), tok.token_to_id('<eos>'), cfg['seq_len']

    def stream(key, limit=None):
        ids = []
        for text in bundle[key]:
            ids.extend(tok.encode(text).ids)
            ids.append(eos)
        n = (len(ids) - 1) // window
        if limit is not None:
            n = min(n, limit * cfg['batch_size'])
        return np.array(ids[:n * window + 1], dtype=np.int64)

    train, val = stream('train_texts'), stream('val_general_texts', 32)
    # Add-one smoothing, with a fixed 10% unigram backoff on seen contexts.
    uni = (np.bincount(train[1:], minlength=vocab) + 1) / (len(train) - 1 + vocab)
    pairs, counts = np.unique(train[:-1] * vocab + train[1:], return_counts=True)
    table = dict(zip(pairs.tolist(), counts.tolist()))
    denom = np.bincount(train[:-1], minlength=vocab)[val[:-1]]
    numer = np.array([table.get(k, 0) for k in val[:-1] * vocab + val[1:]])
    unigram = uni[val[1:]]
    bigram = np.divide(numer, denom, out=unigram.copy(), where=denom > 0)
    def perplexity(prob):
        return math.exp(-np.log(prob).mean())
    return dict(train_targets=len(train)-1, validation_targets=len(val)-1,
                uniform=vocab, unigram=perplexity(unigram),
                bigram=perplexity(.9*bigram + .1*unigram),
                models={name: {'parameters': x['param_count'],
                               'first_loss': x['history'][0]['total_loss'],
                               'last_loss': x['history'][-1]['total_loss'],
                               'validation_perplexity': x['per_layer_val_ppl'][-1],
                               'zero_layers_in_sample': [i+1 for i,s in
                                    enumerate(x['neuron_selectivity']['layer_zero_sparsity']) if s == 1]}
                        for name, x in results['variants'].items()})


if __name__ == '__main__':
    print(json.dumps(compare(Path(__file__).resolve().parents[1] / 'results_colab_full'), indent=2))
