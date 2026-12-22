"""Matched retrieval probes for changing the first attention layer's scope.

No model access. Each sample contains just a tuple of input IDs and one target
ID. See positive_lab/SCOPE_DATA.md for the contrasts and group order.
"""
from __future__ import annotations

from itertools import product
import random

from . import varied_owners as base

NAMES, NOUNS = base.NAMES, base.NOUNS
VOCAB = base.VOCAB + ('and',)
INDEX = {word: i for i, word in enumerate(VOCAB)}
TRAIN_SIZE = base.TRAIN_SIZE
MAX_LENGTH = base.MAX_LENGTH  # conservative shared capacity for the two suites
EVAL_SCENES = 450
OWNERS = dict(full3=3, brief3=3, brief4=4, alternate3=3,
              gap6=3, gap7=3, gap7_alt=3, joined3=3, swap3=3)
ACTIONS = base.ACTIONS + (('held', 'gently lifted', 'lifted and held'),)
LONG_ACTIONS = {'gap6': 'lifted and put away',
                'gap7': 'gently lifted and put away',
                'gap7_alt': 'picked up and put away'}
PAIR_SEED = 114085  # held-out pairs disjoint from both older varied_owners holdouts


def encode(text):
    return tuple(INDEX[word] for word in text.split())


def decode(ids):
    return ' '.join(VOCAB[i] for i in ids)


def pairs():
    ring = list(NOUNS)
    random.Random(PAIR_SEED).shuffle(ring)
    return {tuple(sorted((a, ring[(i+distance) % 25]))):
            {11: 'val', 12: 'test'}.get(distance, 'train')
            for distance in range(1, 13) for i, a in enumerate(ring)}


def _actions(family, pattern, rotation):
    return tuple(ACTIONS[family][(j+rotation) % 3] for j in pattern)


def _facts(story, actions, reverse=False, joined=False):
    order = range(len(story)-1, -1, -1) if reverse else range(len(story))
    text = []
    for pos, i in enumerate(order):
        who, noun = story[i]
        # Join original owners 0 and 1 in both directions, preserving all offsets.
        stop = 'and' if joined and pos == int(reverse) else '.'
        text.append(f'{who} {actions[i]} the {noun} {stop}')
    return encode(' '.join(text))


def _question(frame, name):
    return encode(base.FRAMES[frame]) + (INDEX[name],)


def training(seed):
    """Mixed nonconstant layouts, balanced across frame, queried slot and family."""
    rng = random.Random(637301 + seed)
    schedule = []
    for n, repeats in base.REPEATS.items():
        for block, frame, pattern, rotation, role in product(
                range(repeats), base.TRAIN_FRAMES, base._patterns(n), range(3), range(n)):
            schedule.append((block % len(ACTIONS), frame, pattern, rotation, role))
    rng.shuffle(schedule)
    rules, seen = pairs(), set()
    for family, frame, pattern, rotation, role in schedule:
        story = base._scene(rng, len(pattern), rules, seen)
        name, noun = story[role]
        x = _facts(story, _actions(family, pattern, rotation)) + _question(frame, name)
        yield x, INDEX[noun]


def _swap(story):
    (p, x), (q, y), *rest = story
    return ((q, x), (p, y), *rest)


def _heldout(n, split):
    rng = random.Random(637401 + 10*n + int(split == 'test'))
    rules = pairs()
    reserved = [p for p, part in rules.items() if part == split]
    patterns = base._patterns(n)
    rng.shuffle(patterns)
    plans = []
    for i, pair in enumerate(reserved):
        for j in range(6):
            pattern = patterns[(6*i+j) % len(patterns)]
            for rotation in range(3):
                plans.append((pair, (i+j) % len(ACTIONS), pattern, rotation))
    rng.shuffle(plans)
    seen = set()
    for pair, family, pattern, rotation in plans:
        while True:
            story = base._scene(rng, n, rules, seen, pair)
            if n == 4:
                break
            swapped = tuple(sorted(_swap(story)))
            if swapped not in seen:
                seen.add(swapped)
                break
        yield story, _actions(family, pattern, rotation)


def cases(split='test'):
    """Return all nine probes. Groups of 2*n rows always follow original name order."""
    if split not in ('val', 'test'):
        raise ValueError('Expected val or test')
    out = {key: [] for key in OWNERS}
    for n in (3, 4):
        for original, actions in _heldout(n, split):
            for key, size in OWNERS.items():
                if size != n:
                    continue
                frame = {'full3': 'full', 'alternate3': 'alternate'}.get(key, 'brief')
                story = _swap(original) if key == 'swap3' else original
                verbs = (LONG_ACTIONS[key],)*n if key in LONG_ACTIONS else actions
                answers = dict(story)
                for reverse in (False, True):
                    facts = _facts(story, verbs, reverse, key == 'joined3')
                    for name, _ in original:
                        out[key].append((facts + _question(frame, name), INDEX[answers[name]]))
    return out
