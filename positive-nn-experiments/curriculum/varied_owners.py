"""Matched, variable-length owner retrieval. Pure Python, no corpus or model access.

training(seed, mixed=False) yields (input_id_tuple, answer_id).
heldout(n, mixed=True, split='test') maps frame names to lists of the same pairs.
See positive_lab/VARIED_DATA.md for grouping and controls.
"""
from __future__ import annotations

from itertools import product
import random

from .binding import NAMES as _NAMES, NOUNS as _NOUNS

NAMES, NOUNS = tuple(_NAMES), tuple(_NOUNS)
# The middle words go between the actor and 'the NOUN .'. Each family covers
# offsets 3, 4, 5. Every action entails handling any of the 25 portable objects.
ACTIONS = (('held', 'picked up', 'carefully picked up'),
           ('lifted', 'put away', 'gently put away'))
FRAMES = {
    'short': 'the item handled by',
    'full': 'find the item handled by',
    'long': 'show me the item handled by',
    'alternate': 'show the item handled by',
    'brief': 'item handled by',
}
TRAIN_FRAMES = ('short', 'full', 'long')
_words = ['the', '.'] + [s for family in ACTIONS for s in family] + list(FRAMES.values())
VOCAB = NAMES + NOUNS + tuple(dict.fromkeys(' '.join(_words).split()))
INDEX = {word: i for i, word in enumerate(VOCAB)}
PAIR_SEED = 81623
REPEATS = {2: 1389, 3: 231}
TRAIN_SIZE = 99_900
EVAL_SCENES = 450
MAX_TRAIN_LENGTH = 28
MAX_LENGTH = 35


def encode(text):
    return tuple(INDEX[word] for word in text.split())


def decode(ids):
    return ' '.join(VOCAB[i] for i in ids)


def pairs():
    """Canonical unordered word pairs mapped to train, val or test."""
    ring = list(NOUNS)
    random.Random(PAIR_SEED).shuffle(ring)
    return {tuple(sorted((a, ring[(i+d) % len(ring)]))): {11: 'val', 12: 'test'}.get(d, 'train')
            for d in range(1, 13) for i, a in enumerate(ring)}


def _patterns(n):
    # Rotating each canonical pattern by 0, 1 and 2 covers every nonconstant
    # tuple once and gives identical length counts at every clause position.
    return [(0, *tail) for tail in product(range(3), repeat=n-1) if any(tail)]


def _layout(pattern, rotation, anchor, mixed):
    lengths = tuple((i+rotation) % 3 for i in pattern)
    return lengths if mixed else (lengths[anchor],) * len(lengths)


def _schedule():
    for n, repeats in REPEATS.items():
        patterns = _patterns(n)
        for block in range(repeats):
            for frame in TRAIN_FRAMES:
                for pattern in patterns:
                    for rotation in range(3):
                        for role in range(n):
                            yield pattern, rotation, block % n, (block // n) % 2, role, frame


def _scene(rng, n, rules, seen, hold=()):
    """Sample a fresh unordered set of assignments, with no extra reserved pair."""
    while True:
        nouns = list(hold)
        while len(nouns) < n:
            noun = rng.choice(NOUNS)
            if noun not in nouns and all(rules[tuple(sorted((noun, b)))] == 'train' for b in nouns):
                nouns.append(noun)
        rng.shuffle(nouns)
        story = tuple(zip(rng.sample(NAMES, n), nouns))
        key = tuple(sorted(story))
        if key not in seen:
            seen.add(key)
            return story


def _clauses(story, family, layout):
    return tuple(encode(f'{who} {ACTIONS[family][j]} the {noun} .')
                 for (who, noun), j in zip(story, layout))


def _prompt(facts, target, frame):
    who, noun = target
    return facts + encode(FRAMES[frame]) + (INDEX[who],), INDEX[noun]


def training(seed, mixed=False):
    """For the same seed the two branches differ only in their clause templates."""
    rng = random.Random(seed)
    order = list(_schedule())
    rng.shuffle(order)
    rules, seen = pairs(), set()
    for pattern, rotation, anchor, family, role, frame in order:
        story = _scene(rng, len(pattern), rules, seen)
        layout = _layout(pattern, rotation, anchor, mixed)
        facts = sum(_clauses(story, family, layout), ())
        yield _prompt(facts, story[role], frame)


def heldout(n, mixed=True, split='test'):
    """For every frame return 450 groups of 2*n rows. Never shuffle within groups."""
    if n not in (2, 3, 4) or split not in ('val', 'test'):
        raise ValueError('Expected 2, 3 or 4 owners and split val or test')
    rng = random.Random(90191 + 10*n + int(split == 'test'))
    rules, seen = pairs(), set()
    reserved = [p for p, part in rules.items() if part == split]
    patterns = _patterns(n)
    rng.shuffle(patterns)
    plans = []
    for i, pair in enumerate(reserved):
        for j in range(6):
            pattern = patterns[(6*i+j) % len(patterns)]
            anchor = rng.randrange(n)
            for rotation in range(3):
                plans.append((pair, pattern, rotation, anchor, j % 2))
    rng.shuffle(plans)
    out = {frame: [] for frame in FRAMES}
    for pair, pattern, rotation, anchor, family in plans:
        story = _scene(rng, n, rules, seen, pair)
        layout = _layout(pattern, rotation, anchor, mixed)
        clauses = _clauses(story, family, layout)
        for order in (clauses, clauses[::-1]):
            facts = sum(order, ())
            for target in story:  # original person order even after reversing facts
                for frame in FRAMES:
                    out[frame].append(_prompt(facts, target, frame))
    return out
