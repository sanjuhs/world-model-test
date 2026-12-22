"""Read-only export of verified B checkpoints and separate saved parity data.

No model forward pass. Only the first value returned by build() belongs in
the browser page. The second is the existing evaluation archive in grid order.
"""
from __future__ import annotations

import base64
import hashlib
import io

import numpy as np
from tokenizers import Tokenizer
import torch

from .. import lesson_eval as study
from .. import number_lessons as teach
from ..agreement_eval import require

SEEDS = (101, 202, 303)
PERIODS = ('before', 'after')
FLOATS = 788_480
LAYER_SHAPES = (
    ('q', (64, 64)), ('k', (64, 64)), ('v', (64, 64)), ('o', (64, 64)),
    ('up', (64, 128)), ('down', (128, 64)), ('bias', (2, 128)),
)
SHAPES = (('embedding', (4096, 64)), ('read', (64, 4096))) + tuple(
    (f'layers.{i}.{key}', shape) for i in range(8) for key, shape in LAYER_SHAPES
)


def _model(net, seed, period):
    """Pack raw parameters in the browser's explicit C-order wire layout."""
    require(net.kind == 'B' and not net.training and len(net.layers) == 8
            and torch.all(net.gain == 1), 'Expected a frozen, fully active B model')
    params = dict(net.named_parameters())
    require(set(params) == {key for key, _ in SHAPES} | {'temperature'}, 'Parameter set')
    temperature = params['temperature'].item()
    require(np.isfinite(temperature) and temperature > 0, 'Invalid temperature')
    buffer = np.empty(FLOATS, dtype='<f4')
    offset = 0
    for name, shape in SHAPES:
        t = params[name]
        require(tuple(t.shape) == shape and t.dtype == torch.float32, f'Invalid {name}')
        x = t.detach().cpu().numpy()
        buffer[offset:offset+x.size] = x.ravel(order='C')
        offset += x.size
    require(offset == FLOATS and np.isfinite(buffer).all() and buffer.min() >= 0,
            'Invalid B weight buffer')
    return dict(seed=seed, period=period, temperature=temperature,
                weights=base64.b64encode(buffer.tobytes()).decode('ascii'))


def _join(grids, prefix=''):
    """Arrange old then new subjects, and old then new locations on axis 1."""
    top = np.concatenate((grids[prefix+'known'], grids[prefix+'new_places']), axis=1)
    bottom = np.concatenate((grids[prefix+'new_subjects'], grids[prefix+'both_new']), axis=1)
    return np.concatenate((top, bottom), axis=0)


def _prompts(info, grids):
    tokenizer = Tokenizer.from_file(str(study.p.DATA / 'tokenizer.json'))
    require(tokenizer.get_vocab_size() == 4096, 'Vocabulary size')
    # Preserve leading spaces and show literal special tokens, including <bos>.
    vocab = [tokenizer.decode([i], skip_special_tokens=False) for i in range(4096)]
    nouns = info['nouns'][0] + info['nouns'][1]
    suffixes = info['suffixes'][0] + info['suffixes'][1]
    choices = info['choices']
    require([vocab[i] for i in choices] == [' is', ' are'], 'Unexpected continuations')
    x = _join(grids)
    require(x.shape == (64, 26, 2, 6) and len(nouns) == 64 and len(suffixes) == 26,
            'Prompt dimensions')
    require(np.all(x[..., 0] == tokenizer.token_to_id('<bos>')), 'BOS missing')
    for i, pair in enumerate(nouns):
        for j, suffix in enumerate(suffixes):
            for k, word in enumerate(pair):
                text = ''.join(vocab[t] for t in x[i, j, k, 1:])
                require(text == f'The {word} {suffix}', 'Grid labels do not match IDs')
    return dict(models=[], vocab=vocab, nouns=nouns, suffixes=suffixes,
                choices=choices, prompts=x.tolist())


def build():
    """Return (pack, expected), with reference shape [6,64,26,2,5].

    Axes are model, noun, suffix, subject number and measurement. The five
    measurements are the is and are logits, log normalizer and respective ranks.
    This function never writes either object to disk.
    """
    torch.set_num_threads(1)
    info, grids, items = study.verify()
    require(info['raw_order'] == ['is', 'are', 'logsumexp', 'rank_is', 'rank_are'],
            'Changed reference columns')
    pack = _prompts(info, grids)
    expected = []
    cohort = teach.inputs()
    trained = {row['seed']: row for row in items if row['arm'] == 'B' and row['trained']}
    require(set(trained) == set(SEEDS), 'Incomplete B cohort')
    for seed in SEEDS:
        item = trained[seed]
        key = f'B_{seed}_trained'
        require(item['key'] == key, 'Model identity')
        before, after = study.start_and_finish(item, cohort)
        raw = (study.OUT / f'{key}.npz').read_bytes()
        meta = study.read(study.OUT / f'{key}.json')
        require(hashlib.sha256(raw).hexdigest() == meta['sha256'], 'Changed reference archive')
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            for period, net in zip(PERIODS, (before, after), strict=True):
                ref = _join(archive, period+'_')
                require(ref.shape == (64, 26, 2, 5) and np.isfinite(ref).all(), 'Reference shape')
                pack['models'].append(_model(net, seed, period))
                expected.append(ref.tolist())
    return pack, expected
