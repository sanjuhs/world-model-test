"""Self-contained, syntactically padded balanced speaker dataset (zero external corpus needed).

Eliminates both shortcuts identified in Phase 1.5:
  1. Role balance: 50% 'asked for', 50% 'wanted' in both clauses and questions.
  2. Variable syntactic padding: modifiers of length 0, 1, or 2 tokens ('', 'the',
     'some', 'fresh', 'sweet', 'the fresh', 'some sweet') sampled independently
     per clause and question, defeating fixed-offset copying.

Also isolates:
  - 40 familiar names (in QA + neutral prose)
  - 16 prose-only held-out names (neutral prose only, NEVER in train QA)
  - 12 nonce names + 12 nonce foods (neutral prose only, NEVER in train QA)
  - OOD openings & modifiers (neutral prose only, NEVER in train QA stories)
"""
from __future__ import annotations

from itertools import combinations
import random

SPECIAL = ('<pad>', '<unk>', '<bos>', '<eos>')

FAMILIAR_NAMES = (
    'Ada', 'Alex', 'Arlo', 'Ben', 'Cara', 'Dan', 'Eli', 'Emma',
    'Eva', 'Finn', 'Gina', 'Hugo', 'Iris', 'Ivan', 'Jack', 'Jane',
    'Joe', 'John', 'Joy', 'June', 'Kai', 'Kate', 'Leo', 'Lily',
    'Lina', 'Luca', 'Mara', 'Max', 'Maya', 'Mia', 'Milo', 'Nina',
    'Nora', 'Omar', 'Owen', 'Rosa', 'Sara', 'Tess', 'Tim', 'Zoe',
)
PROSE_ONLY_NAMES = (
    'Alma', 'Bram', 'Cora', 'Dina', 'Ezra', 'Faye', 'Gwen', 'Hank',
    'Jude', 'Lena', 'Mina', 'Nico', 'Opal', 'Paul', 'Ruby', 'Seth',
)
NONCE_NAMES = (
    'Blex', 'Drov', 'Farn', 'Glim', 'Hork', 'Jelp',
    'Krav', 'Morn', 'Nulp', 'Plix', 'Quaz', 'Zorx',
)
FAMILIAR_FOODS = (
    'apples', 'pears', 'plums', 'peaches', 'cherries',
    'berries', 'grapes', 'lemons', 'limes', 'mangoes',
    'melons', 'olives', 'onions', 'carrots', 'beans',
    'peas', 'figs', 'dates', 'nuts', 'seeds',
)
NONCE_FOODS = (
    'blips', 'crons', 'drefs', 'flums', 'grizz', 'halks',
    'jorts', 'klibs', 'morgs', 'nacks', 'prigs', 'torks',
)

SEEN_OPENINGS = (
    'At lunch ,',
    'At dinner ,',
    'At breakfast ,',
    'In the kitchen ,',
)
OOD_OPENINGS = (
    'One day ,',
    'At the park ,',
)
SEEN_MODS = ('', 'the', 'some', 'fresh', 'sweet', 'the fresh', 'some sweet')
OOD_MODS = ('warm', 'bright', 'the warm', 'some bright')
FILLERS = (
    '',
    '',
    '',
    'A bell rang .',
    'The clock ticked .',
    'Rain fell outside .',
)
EXTRA_WORDS = (
    'asked', 'for', 'wanted', 'Who', '?', '.', ',', 'and', 'went', 'to', 'park',
    'saw', 'liked', 'held', 'found', 'moved', 'past', 'near', 'with', 'a', 'day',
    'garden', 'window', 'sky', 'morning', 'room', 'quiet', 'was', 'is', 'very',
    'happy', 'calm', 'looked', 'outside', 'one', 'Two', 'birds', 'sang', 'by',
    'tree', 'river', 'walked', 'home', 'together', 'talked', 'about', 'book',
    'bright', 'warm', 'sun', 'soft', 'breeze', 'the', 'some', 'fresh', 'sweet',
    'At', 'One', 'In', 'in', 'were', 'lunch', 'dinner', 'breakfast', 'kitchen', 'A', 'bell',
    'rang', 'The', 'clock', 'ticked', 'Rain', 'fell', 'park',
)

_ALL_TOKENS = (
    list(SPECIAL)
    + list(FAMILIAR_NAMES)
    + list(PROSE_ONLY_NAMES)
    + list(NONCE_NAMES)
    + list(FAMILIAR_FOODS)
    + list(NONCE_FOODS)
    + list(EXTRA_WORDS)
)
VOCAB = tuple(dict.fromkeys(_ALL_TOKENS))
INDEX = {tok: i for i, tok in enumerate(VOCAB)}
PAD, UNK, BOS, EOS = 0, 1, 2, 3
SEED = 702101
TRAIN_GROUPS = 12_000
NEUTRAL_PROSE = 8_000
EVAL_GROUPS = 400


def encode(text: str) -> list[int]:
    return [INDEX[tok] for tok in text.split()]


def decode(ids: list[int]) -> str:
    return ' '.join(VOCAB[i] for i in ids)


def _mod_phrase(mod: str, food: str) -> str:
    return f'{mod} {food}' if mod else food


def _group_records(rng: random.Random, names: tuple[str, str], foods: tuple[str, str],
                   openings: tuple[str, ...], mods: tuple[str, ...],
                   fillers: tuple[str, ...] = FILLERS,
                   balanced_roles: bool = True) -> list[dict]:
    """Generate a 4-prompt counterfactual group: 2 owner swaps x 2 queried foods."""
    a, b = names
    x, y = foods
    opening = rng.choice(openings)
    order = rng.randrange(2)
    filler = rng.choice(fillers)
    # Sample modifiers independently per slot so fixed-offset copying fails.
    mx = rng.choice(mods)
    my = rng.choice(mods)
    qx_mod = rng.choice(mods)
    qy_mod = rng.choice(mods)
    # Alternate which clause uses 'asked for' vs 'wanted' randomly (50/50 balanced).
    ask_first = bool(rng.randrange(2)) if balanced_roles else True

    recs = []
    for first, second in ((a, b), (b, a)):
        if ask_first:
            c1 = f'{first} asked for {_mod_phrase(mx, x)} .'
            c2 = f'{second} wanted {_mod_phrase(my, y)} .'
            role_x, role_y = 'requester', 'declarative'
        else:
            c1 = f'{first} wanted {_mod_phrase(mx, x)} .'
            c2 = f'{second} asked for {_mod_phrase(my, y)} .'
            role_x, role_y = 'declarative', 'requester'
        clauses = [c1, c2]
        if order:
            clauses.reverse()
        story = f'{opening} ' + ' '.join(clauses) + (f' {filler}' if filler else '')
        for food, qmod, ans, alt, role in (
            (x, qx_mod, first, second, role_x),
            (y, qy_mod, second, first, role_y),
        ):
            verb = rng.choice(('wanted', 'asked for'))
            prompt = f'{story} Who {verb} {_mod_phrase(qmod, food)} ?'
            p_ids = [BOS] + encode(prompt)
            a_ids = encode(f'{ans} .') + [EOS]
            alt_ids = encode(f'{alt} .') + [EOS]
            recs.append(dict(
                prompt_text=prompt,
                answer_text=ans,
                prompt_ids=p_ids,
                answer_ids=a_ids,
                alt_ids=alt_ids,
                role=role,
                full_x=p_ids + a_ids[:-1],
                full_y=p_ids[1:] + a_ids,
                answer_start=len(p_ids) - 1,  # index in full_y where answer begins
            ))
    return recs


def _neutral_prose(rng: random.Random) -> list[list[int]]:
    """Expose ALL names (familiar, prose-only, nonce), nonce foods, and OOD words in neutral prose.

    CRITICAL: OOD modifiers ('warm', 'bright') and OOD openings ('One day ,', 'At the park ,')
    appear ONLY here, never in training QA stories. Prose-only names, nonce names, and nonce
    foods NEVER appear in training QA stories or answers.
    """
    all_names = FAMILIAR_NAMES + PROSE_ONLY_NAMES + NONCE_NAMES
    lines = []
    for i in range(NEUTRAL_PROSE):
        kind = i % 5
        a, b = rng.sample(all_names, 2)
        if kind == 0:
            lines.append(encode(f'One day , {a} and {b} walked to the park .'))
        elif kind == 1:
            nfood = rng.choice(NONCE_FOODS)
            lines.append(encode(f'At the park , {a} saw a bright {nfood} near the tree .'))
        elif kind == 2:
            mod = rng.choice(('warm', 'bright'))
            lines.append(encode(f'The {mod} sun looked calm outside the quiet window .'))
        elif kind == 3:
            nf = rng.choice(NONCE_FOODS)
            lines.append(encode(f'{a} talked about {nf} with {b} in the morning .'))
        else:
            lines.append(encode(f'{a} and {b} were happy by the river together .'))
    return lines


def build_dataset(seed: int = SEED) -> dict:
    rng = random.Random(seed)
    all_pairs = list(combinations(FAMILIAR_FOODS, 2))
    rng.shuffle(all_pairs)
    held_pairs = all_pairs[:40]
    train_pairs = all_pairs[40:]
    nonce_pairs = list(combinations(NONCE_FOODS, 2))

    train_groups = []
    for _ in range(TRAIN_GROUPS):
        na, nb = rng.sample(FAMILIAR_NAMES, 2)
        fx, fy = rng.choice(train_pairs)
        if rng.randrange(2):
            fx, fy = fy, fx
        g = _group_records(rng, (na, nb), (fx, fy), SEEN_OPENINGS, SEEN_MODS)
        train_groups.append(g)

    prose_seqs = []
    for toks in _neutral_prose(rng):
        full_x = [BOS] + toks
        full_y = toks + [EOS]
        prose_seqs.append(dict(full_x=full_x, full_y=full_y, answer_start=None))

    def make_eval(name_pool, food_pairs, openings, mods, fillers=FILLERS):
        groups = []
        used = set()
        while len(groups) < EVAL_GROUPS:
            na, nb = rng.sample(name_pool, 2)
            fx, fy = rng.choice(food_pairs)
            if rng.randrange(2):
                fx, fy = fy, fx
            key = (tuple(sorted((na, nb))), tuple(sorted((fx, fy))))
            if key in used:
                continue
            used.add(key)
            groups.append(_group_records(rng, (na, nb), (fx, fy), openings, mods, fillers=fillers))
        return groups

    eval_slices = {
        'familiar_padded': make_eval(FAMILIAR_NAMES, held_pairs, SEEN_OPENINGS, SEEN_MODS),
        'new_names_padded': make_eval(PROSE_ONLY_NAMES, held_pairs, SEEN_OPENINGS, SEEN_MODS),
        'ood_padding': make_eval(FAMILIAR_NAMES, held_pairs, OOD_OPENINGS, OOD_MODS, fillers=('',)),
        'nonce_binding': make_eval(NONCE_NAMES, nonce_pairs, SEEN_OPENINGS, SEEN_MODS),
    }

    return dict(
        seed=seed,
        vocab=VOCAB,
        train_pairs=train_pairs,
        held_pairs=held_pairs,
        train_groups=train_groups,
        prose_seqs=prose_seqs,
        eval_slices=eval_slices,
    )
