"""A fixed, lexically disjoint number-agreement grid for a transfer check.

build() follows curriculum.agreement. grid(nouns, suffixes) also accepts
either study's lists so the two crossed grids use exactly the same encoding.
Only the tokenizer and four pretraining streams are needed.
"""
from __future__ import annotations

import numpy as np
from tokenizers import Tokenizer

from .loader import BOS, DATA

# Inflections are explicit so a later grammar change cannot affect the split.
_SUBJECTS = (
    ('balloon', 'balloons'), ('bean', 'beans'), ('berry', 'berries'),
    ('branch', 'branches'), ('butterfly', 'butterflies'), ('cat', 'cats'),
    ('chicken', 'chickens'), ('crayon', 'crayons'), ('dish', 'dishes'),
    ('elephant', 'elephants'), ('feather', 'feathers'), ('friend', 'friends'),
    ('grape', 'grapes'), ('kid', 'kids'), ('muffin', 'muffins'),
    ('nut', 'nuts'), ('pack', 'packs'), ('page', 'pages'),
    ('parent', 'parents'), ('roll', 'rolls'), ('snack', 'snacks'),
    ('stone', 'stones'), ('treat', 'treats'), ('wheel', 'wheels'),
)
_SUFFIXES = (
    'by the car', 'by the cars',
    'near the house', 'near the houses',
    'beside the boat', 'beside the boats',
    'behind the bush', 'behind the bushes',
    'beside the swing', 'beside the swings',
)


def _tokenizer():
    return Tokenizer.from_file(str(DATA / 'tokenizer.json'))


def grid(nouns, suffixes):
    """Encode the argument lists as int64 [subject, suffix, number, position]."""
    tok = _tokenizer()
    prompts = np.empty((len(nouns), len(suffixes), 2, 6), dtype=np.int64)
    prompts[..., 0] = BOS
    for i, (singular, plural) in enumerate(nouns):
        for j, suffix in enumerate(suffixes):
            for k, noun in enumerate((singular, plural)):
                ids = tok.encode(f'The {noun} {suffix}', add_special_tokens=False).ids
                if len(ids) != 5:
                    raise ValueError(f'Expected five ordinary tokens for {noun!r}, {suffix!r}')
                prompts[i, j, k, 1:] = ids
    return prompts


def build():
    """Return prompts, noun pairs, adjacent suffix pairs, choices and ID counts.

    Both number axes start with singular. The bare diagnostic is prompts[:,0,:,:3].
    Counts include all training appearances of a token, including subword uses.
    """
    tok = _tokenizer()
    nouns, suffixes = list(_SUBJECTS), list(_SUFFIXES)
    prompts = grid(nouns, suffixes)
    is_id, = tok.encode(' is', add_special_tokens=False).ids
    are_id, = tok.encode(' are', add_special_tokens=False).ids
    counts = np.zeros(tok.get_vocab_size(), dtype=np.int64)
    for stage in range(1, 5):
        ids = np.fromfile(DATA / f'train_{stage}.bin', dtype='<u2')
        counts += np.bincount(ids, minlength=len(counts))
    return prompts, nouns, suffixes, (is_id, are_id), counts[prompts[:, 0, :, 2]].tolist()
