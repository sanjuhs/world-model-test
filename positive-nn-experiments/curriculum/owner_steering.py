"""Fresh matched owner edits for the 230503 split. No model or file access.

The two potential target objects form the reserved noun pair. The queried
owner keeps a third object. Only the two other names change places.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import random

from . import scope_data as d

RING = 230503
SEED = 720419


@dataclass(frozen=True)
class Scene:
    a: tuple[int, ...]
    b: tuple[int, ...]
    query: int
    target: int
    other: int
    absent: int
    answer: int
    target_a: int
    target_b: int


def cases() -> list[Scene]:
    rng = random.Random(SEED)
    ring = list(d.NOUNS)
    random.Random(RING).shuffle(ring)
    names = rng.sample(d.NAMES, 20)
    shifts = rng.sample(range(1, 20), 19)

    # At distance 12 the endpoints form a test pair. Distances 1..10
    # from both endpoints give training links to the fixed answer.
    allowed = [k for k in range(25) if 1 <= min(k, 25-k) <= 10
               and 1 <= abs(k-12) <= 10]
    offsets = allowed + rng.sample(allowed, 20-len(allowed))

    # Adjacent permutations in each triple are cyclic rotations. This gives
    # every ordered query/target slot combination 83 or 84 occurrences.
    orders = ((0, 1, 2), (1, 2, 0), (2, 0, 1),
              (0, 2, 1), (1, 0, 2), (2, 1, 0))
    verbs = [d._actions(f, p, r) for f, p, r in
             product(range(3), d.base._patterns(3), range(3))]
    rng.shuffle(verbs)
    verbs = (verbs*7)[:500]
    rng.shuffle(verbs)

    scenes = []
    for i, x in enumerate(ring):
        y = ring[(i+12) % 25]
        # Each role sees every name once per noun pair. Across pairs each
        # query is matched to every other name once or twice in each role.
        gaps = [shifts[(i+j) % 19] for j in (0, 6+i//19, 12+i//19)]
        slots = [orders[(20*i+j) % 6] for j in range(20)]
        rng.shuffle(slots)
        rng.shuffle(offsets)
        flip = rng.sample([False, True]*10, 20)
        for j, order in enumerate(slots):
            q = names[j]
            t, r, absent = (names[(j+g) % 20] for g in gaps)
            answer = ring[(i+offsets[j]) % 25]
            ta, tb = (y, x) if flip[j] else (x, y)
            actions = verbs.pop()
            objects = (answer, ta, tb)
            question = d._question('brief', q)

            def render(people):
                story = tuple((people[k], objects[k]) for k in order)
                return d._facts(story, actions) + question

            scenes.append(Scene(render((q, t, r)), render((q, r, t)),
                                *(d.INDEX[w] for w in (q, t, r, absent, answer, ta, tb))))
    rng.shuffle(scenes)
    return scenes
