"""Match objects to actor-action pairs. Pure Python, no external data or models.

Rows are (facts ID tuple, query ID tuple, answer ID). All clauses end in a
separate period token. See positive_lab/ACTION_PAIRS.md for paired controls.
"""
from __future__ import annotations

from itertools import combinations, groupby, permutations
import random

from .scope_data import VOCAB, INDEX, NAMES, NOUNS, decode, encode

TRAIN_SIZE = 69_120
SCENES = 400
COUNTS = dict(unique4=4, familiar4=4, novel4=4, rephrase4=4, novel6=6)
ACTIONS = tuple(map(encode, ('held', 'lifted', 'picked up', 'put away')))
PEOPLE = tuple(map(INDEX.get, NAMES))
OBJECTS = tuple(map(INDEX.get, NOUNS))
THE, DOT, ITEM, BY = map(INDEX.get, ('the', '.', 'item', 'by'))
HELDOUT = dict(zip(random.Random(440163).sample(PEOPLE, len(PEOPLE)), ACTIONS*5))


def heldout_pair(name_id, query_ids):
    """Accept a full question, with optional leading 'the', or the action alone."""
    words = tuple(query_ids)
    if words[:1] == (THE,):
        words = words[1:]
    if words[:1] == (ITEM,) and words[-2:-1] == (BY,):
        words = words[1:-2]
    if words not in ACTIONS:
        raise ValueError('Expected an action or a complete item question')
    return HELDOUT[name_id] == words


def noun_pairs():
    """Partition canonical pairs of token IDs on a fresh 25-object ring."""
    ring = random.Random(619202).sample(OBJECTS, len(OBJECTS))
    return {tuple(sorted((a, ring[(i+d) % 25]))): {11: 'val', 12: 'test'}.get(d, 'train')
            for d in range(1, 13) for i, a in enumerate(ring)}


def _eligible(actions):
    return [name for name in PEOPLE if HELDOUT[name] not in actions]


def _schedule(rng):
    """Counterbalance queried slots within each ordered name-action layout."""
    schedule = []
    for actions in combinations(ACTIONS, 2):
        deck = _eligible(actions)
        for order in permutations(range(4)):
            for _ in range(6):
                rng.shuffle(deck)
                for i in range(10):
                    a, b, c, d = (deck[(i+j) % 10] for j in range(4))
                    for left, right in (((a, b), (c, d)), ((c, d), (a, b))):
                        for slot in range(4):
                            schedule.append((actions, order, left, right, slot))
    rng.shuffle(schedule)
    return schedule


def _objects(rng, rules, layouts, seen, hold=()):
    """Draw distinct objects with only the requested exception to training pairs."""
    n = len(layouts[0])
    while True:
        items = list(hold)
        for x in rng.sample(OBJECTS, len(OBJECTS)):
            if x not in items and all(rules[tuple(sorted((x, y)))] == 'train' for y in items):
                items.append(x)
                if len(items) == n:
                    break
        if len(items) < n:
            continue
        rng.shuffle(items)
        keys = [tuple(sorted(zip(layout, items))) for layout in layouts]
        if seen.isdisjoint(keys):
            seen.update(keys)
            return items


def _facts(layout, items):
    return tuple(t for (name, action), noun in zip(layout, items)
                 for t in (name, *action, THE, noun, DOT))


def _query(name, action, rephrase=False):
    return ((THE,) if rephrase else ()) + (ITEM, *action, BY, name)


def training(seed, repeated=True):
    """Same seed gives identical objects, actions, questions, answers and lengths."""
    rng = random.Random(790701 + seed)
    rules, seen = noun_pairs(), set()
    for actions, order, main, other, slot in _schedule(rng):
        # Each pair of grids exchanges names on the action that was not asked.
        # Generate both layouts before choosing a stream so rejection sampling
        # and all future random choices remain aligned.
        asked = order[slot] % 2
        grid = tuple((main[c//2], actions[c%2]) for c in order)
        unique = tuple(((main if c%2 == asked else other)[c//2], actions[c%2]) for c in order)
        items = _objects(rng, rules, (grid, unique), seen)
        yield _facts(grid if repeated else unique, items), _query(*grid[slot]), items[slot]


def _plans(rng, n):
    # Equal representation per held-out name. Its action occupies the four
    # positions equally, or within one occurrence for the six-fact extension.
    plans = []
    for i, (name, forbidden) in enumerate(HELDOUT.items()):
        others = [v for v in ACTIONS if v != forbidden]
        for j in range(20):
            plans.append((name, forbidden, others[(i//4+j) % 3], (i*20+j) % n))
    rng.shuffle(plans)
    return plans


def _layouts(rng, n, name, forbidden, familiar, slot):
    actions = (forbidden, familiar)
    people = rng.sample(_eligible(actions), 4)
    order = [(p, v) for p in range(n//2) for v in actions][1:]
    rng.shuffle(order)
    order.insert(slot, (0, forbidden))
    novel = tuple((name if p == 0 else people[p], v) for p, v in order)
    if n == 6:
        return {'novel6': novel}
    keep = rng.choice(actions)
    return {
        'novel4': novel,
        'familiar4': tuple((people[p], v) for p, v in order),
        'unique4': tuple((people[p if v == keep else p+2], v) for p, v in order),
    }


def _group(layout, items, rephrase=False):
    for facts in (_facts(layout, items), _facts(layout[::-1], items[::-1])):
        for (name, action), noun in zip(layout, items):
            yield facts, _query(name, action, rephrase), noun


def cases(split='test'):
    """Each consecutive 2*COUNTS[key] rows ask all facts in both fact orders."""
    if split not in ('val', 'test'):
        raise ValueError('Expected val or test')
    out = {key: [] for key in COUNTS}
    rules = noun_pairs()
    for n in (4, 6):
        rng = random.Random(791011 + 10*n + int(split == 'test'))
        holds = [pair for pair, part in rules.items() if part == split]*16
        rng.shuffle(holds)
        seen = set()
        for hold, plan in zip(holds, _plans(rng, n), strict=True):
            layouts = _layouts(rng, n, *plan)
            items = _objects(rng, rules, tuple(layouts.values()), seen, hold)
            for key, layout in layouts.items():
                out[key].extend(_group(layout, items))
            if n == 4:
                out['rephrase4'].extend(_group(layouts['novel4'], items, rephrase=True))
    return out


def verb_pairs(rows):
    """Yield indices of two questions for one actor in identical facts, novel first.

    Pass the rows of one evaluation case. The two story orders are separate.
    A unique-actor case gives no pairs.
    """
    for _, group in groupby(enumerate(rows), key=lambda e: e[1][0]):
        pending = {}
        for i, (_, query, _) in group:
            name = query[-1]
            if name in pending:
                j = pending.pop(name)
                yield (i, j) if heldout_pair(name, query) else (j, i)
            else:
                pending[name] = i
