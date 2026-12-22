"""Number agreement probe using the frozen tokenizer and training streams only.

Axis order is subject pair, suffix, subject number (singular then plural),
token position. Adjacent suffixes vary only in the last noun's number.
The bare diagnostic is prompts[..., :3]. Counts are training token frequencies.
"""
from __future__ import annotations

import numpy as np
from tokenizers import Tokenizer

from .loader import BOS, DATA

# Common countable nouns with one token for each space-prefixed surface form.
_SUBJECTS = (
    'animal ant apple ball banana bell bird block book bug cake card carrot '
    'cherry coin cookie cup drum duck egg fig hat key lemon letter melon '
    'onion orange peach pear plum ring seed shell shoe sock spoon stamp stick toy'
).split()
# The subject set is disjoint from these intervening nouns.
_LOCATIONS = (
    'in the picture', 'by the tree', 'near the flower', 'beside the basket',
    'behind the box', 'near the rock', 'by the bag', 'beside the plant',
)


def _forms(word):
    if word == 'cherry':
        return word, 'cherries'
    return word, word + ('es' if word.endswith(('ch', 'x')) else 's')


def build():
    """Return (prompts, nouns, suffixes, choices, counts). No model access.

    Each suffix is given without a leading space. Decode an input without its
    BOS as 'The ' + noun + ' ' + suffix. Choices encode ' is' and ' are'.
    counts[i] gives the frequency of each of the two IDs at subject position 2
    in the four training binaries, including replay and subword uses.
    """
    tokenizer = Tokenizer.from_file(str(DATA / 'tokenizer.json'))

    def single(word):
        ids = tokenizer.encode(word, add_special_tokens=False).ids
        if len(ids) != 1:
            raise ValueError(f'Expected one token for {word!r}')
        return ids[0]

    nouns = [_forms(s) for s in _SUBJECTS]
    suffixes = [form for suffix in _LOCATIONS for form in _forms(suffix)]
    choices = (single(' is'), single(' are'))
    noun_ids = np.array([[single(' '+n) for n in pair] for pair in nouns], dtype=np.int64)
    suffix_ids = np.array([[single(' '+w) for w in s.split()] for s in suffixes], dtype=np.int64)
    prompts = np.empty((len(nouns), len(suffixes), 2, 6), dtype=np.int64)
    prompts[..., 0] = BOS
    prompts[..., 1] = single('The')
    prompts[..., 2] = noun_ids[:, None, :]
    prompts[..., 3:] = suffix_ids[None, :, None, :]

    frequencies = np.zeros(tokenizer.get_vocab_size(), dtype=np.int64)
    for i in range(1, 5):
        stream = np.fromfile(DATA / f'train_{i}.bin', dtype='<u2')
        frequencies += np.bincount(stream, minlength=len(frequencies))
    return prompts, nouns, suffixes, choices, frequencies[noun_ids].tolist()
