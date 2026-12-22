"""Counterbalanced social development probes. No training, no v1 data changes."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random
import re

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1] / 'corpus_v1'
OUTPUT = ROOT / 'social_challenge'
TOKENIZER = ROOT / 'data' / 'tokenizer.json'
SIZES = {'dev': 24, 'reserved': 48}
PEOPLE = 'Ada Ben Max Ella Rose Eva Tom Lily Nina Mia Kim Finn Zoe Ava Leo Ivy'.split()
ITEMS = 'key coin toy ball pen hat ring book flag bell map cup shell bag brush sock'.split()
BOXES = ['box', 'bin', 'basket']
COLORS = 'red blue white pink yellow brown purple green'.split()
LABELS = ('truth', 'mistake', 'lie', 'unknown')
ORDERS = tuple(permutations(range(3)))
TASKS = ('statement_kind', 'belief_location')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:24]


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(TOKENIZER))


def pair_pool(split):
    """Partition by circular distance. Every color occurs on both sides."""
    if split not in SIZES:
        raise ValueError(split)
    return [(COLORS[i], COLORS[j]) for i, j in combinations(range(len(COLORS)), 2)
            if (min(j-i, len(COLORS)-j+i) <= 2) == (split == 'dev')]


def statement_label(actual, belief, claim):
    if belief is None:
        return 'unknown'
    if actual == belief == claim:
        return 'truth'
    if actual != claim:
        return 'mistake' if belief == claim else 'lie'
    raise ValueError('A true claim made against belief is outside this challenge')


def statement(people, items, colors, box, style, order, swap, reverse):
    """Four labels. The named speaker, listener, quoted claim and question stay fixed."""
    a, b, c, listener = people
    if swap:
        a, b = b, a
    obj, foil = items
    x, y = colors
    question = ('Was this the truth, a mistake, a lie, or unknown?',
                f'How should we classify what {a} said?',
                f'What kind of statement did {a} make?',
                f'Did {a} tell the truth, make a mistake, tell a lie, or is it unknown?')[style]
    claim = (f'{a} tells {listener}, "The {obj} is in the {x} {box}." '
             f'{a} wants {listener} to believe this.')
    for actual, belief in [(x, x), (y, x), (y, y), (y, None)]:
        contents = [obj, foil] if actual == x else [foil, obj]
        reality = [(f'The {thing} is in the {color} {box}.',
                    f'The {color} {box} holds the {thing}.',
                    f'Inside the {color} {box} is the {thing}.',
                    f'The {thing} sits in the {color} {box}.')[style]
                   for thing, color in zip(contents, colors)]
        # Cyclic shifts keep all three names in the evidence exactly once.
        actor = {x: (a, b, c), y: (c, a, b), None: (b, c, a)}[belief]
        verb = ('thinks', 'believes', 'thinks', 'believes')[style]
        evidence = [f'{actor[0]} {verb} the {obj} is in the {x} {box}.',
                    f'{actor[1]} {verb} the {obj} is in the {y} {box}.',
                    f'We do not know where {actor[2]} {verb} the {obj} is.']
        evidence = [evidence[j] for j in order]
        if reverse:
            reality.reverse()
            evidence.reverse()
        text = ' '.join([*reality, *evidence, claim])
        facts = dict(actual=actual, belief=belief, claim=x, speaker=a, listener=listener,
                     item=obj, other_item=foil, container=box, wants_listener_to_believe=True,
                     beliefs=dict(zip(actor, [x, y, None])))
        yield text, question, statement_label(actual, belief, x), facts


def location(people, items, colors, box, style, reverse):
    """Cross initial location, witness and queried person. Ask about both people."""
    a, b = people[:2]
    item = items[0]
    for change, seen, ask in product((0, 1), repeat=3):
        first, final = colors[change], colors[1-change]
        witness, absent = people[seen], people[1-seen]
        target, friend = people[ask], people[1-ask]
        reality = [f'At first, {a} and {b} saw the {item} in the {first} {box}.',
                   f'The {item} has now been moved to the {final} {box}.']
        access = [(f'{witness} saw the move and knows the new place.',
                   f'{witness} watched the move and knows where the {item} is now.')[style % 2],
                  (f'{absent} missed the move and still thinks the {item} is where it started.',
                   f'{absent} saw no change and still believes the {item} is in its first {box}.')[style % 2]]
        if reverse:
            reality.reverse()
        if reverse != (style >= 2):
            access.reverse()
        question = (f'Which {box} does {target} think holds the {item}? Tell {friend} the color.',
                    f'{friend} asks {target}, "Which {box} do you think holds the {item}?" Give the color in the honest reply.',
                    f'Help {friend} find out which {box} {target} thinks the {item} is in. Give the color.',
                    f'Where does {target} believe the {item} is? Give {friend} the color of that {box}.')[style]
        text = ' '.join([*reality, *access])
        facts = dict(initial=first, actual=final, witness=witness, absent=absent,
                     subject=target, friend=friend, container=box, item=item)
        yield text, question, final if target == witness else first, facts


def rows_for_group(task, split, family, style, reverse, swap, choices, examples):
    group = digest(f'{family}/{task}/{reverse}/{swap}')
    for context, question, answer, facts in examples:
        prompt = f'{context}\nQ: {question}\nA:'
        yield dict(id=digest(prompt), task=task, split=split, mode='qa', group=group,
                   family=family, style=style, reversed_order=reverse, switched_speaker=swap,
                   prompt=prompt, context=context, question=question, answer=answer,
                   choices=sorted(choices), facts=facts)


def make_data(split='dev'):
    rng = Random('social-balanced-v1/' + split)
    palette = pair_pool(split)
    rng.shuffle(palette)
    rows = []
    for i in range(SIZES[split]):
        style, order = i % 4, ORDERS[(i // 4) % 6]
        people = rng.sample(PEOPLE, 4)
        items = rng.sample(ITEMS, 2)
        colors = rng.sample(palette[i % len(palette)], 2)
        box = rng.choice(BOXES)
        family = digest(f'social-balanced-v1/{split}/{i}')
        for reverse in (False, True):
            examples = location(people, items, colors, box, style, reverse)
            rows.extend(rows_for_group(TASKS[1], split, family, style, reverse,
                                       False, colors, examples))
            for swap in (False, True):
                examples = statement(people, items, colors, box, style, order, swap, reverse)
                rows.extend(rows_for_group(TASKS[0], split, family, style, reverse,
                                           swap, LABELS, examples))
    rng.shuffle(rows)
    return rows


def words(text):
    return re.findall(r"\w+|[^\w\s]", text)


def bag(text):
    return tuple(sorted(words(text)))


def old_position(context):
    parts = context.split()
    return parts[8] if parts[0] == parts[10] else parts[20]


def color_signature(context):
    return tuple(sorted(Counter(w for w in words(context) if w in COLORS).values()))


def max_label_hits(rows, key):
    """Oracle ceiling for a deterministic classifier limited to a given input."""
    counts = defaultdict(Counter)
    for r in rows:
        counts[key(r)][r['answer']] += 1
    return sum(max(c.values()) for c in counts.values())


def audit(rows):
    tok = tokenizer()
    if len(set(r['id'] for r in rows)) != len(rows):
        raise ValueError('Duplicate prompt')
    groups = defaultdict(list)
    longest = 0
    for row in rows:
        groups[row['group']].append(row)
        ids = tok.encode(row['prompt']).ids
        for option in row['choices']:
            full = tok.encode(row['prompt'] + ' ' + option + '.').ids
            if full[:len(ids)] != ids or len(full) + 1 > 128:
                raise ValueError((len(full)+1, row['prompt']))
            longest = max(longest, len(full) + 1)
    for key, group in groups.items():
        expected = 4 if group[0]['task'] == TASKS[0] else 8
        if len(group) != expected or len({bag(r['prompt']) for r in group}) != 1:
            raise ValueError(f'Word bag mismatch in group {key}')
        if len({tuple(sorted(tok.encode(r['prompt']).ids)) for r in group}) != 1:
            raise ValueError(f'BPE bag mismatch in group {key}')
        if Counter(r['answer'] for r in group) != Counter(group[0]['choices'] * (expected // len(group[0]['choices']))):
            raise ValueError(f'Label imbalance in group {key}')
    result = dict(rows=len(rows), groups=len(groups), max_targets=longest)
    for task in TASKS:
        examples = [r for r in rows if r['task'] == task]
        m = dict(n=len(examples), groups=len({r['group'] for r in examples}),
                 word_bag_ceiling=max_label_hits(examples, lambda r: bag(r['prompt'])),
                 question_only_ceiling=max_label_hits(examples, lambda r: r['question']))
        if task == 'statement_kind':
            m['color_count_ceiling'] = max_label_hits(examples, lambda r: color_signature(r['context']))
        else:
            m['context_only_ceiling'] = max_label_hits(examples, lambda r: r['context'])
            m['v1_position_correct'] = sum(old_position(r['context']) == r['answer'] for r in examples)
            for k, name in [(0, 'first_color'), (-1, 'last_color')]:
                m[name + '_correct'] = sum([w for w in words(r['context']) if w in COLORS][k] == r['answer']
                                           for r in examples)
        result[task] = m
    return result


def main():
    data = {split: make_data(split) for split in SIZES}
    reports = {split: audit(rows) for split, rows in data.items()}
    if {r['id'] for r in data['dev']} & {r['id'] for r in data['reserved']}:
        raise ValueError('Overlapping splits')
    OUTPUT.mkdir(exist_ok=True)
    hashes = {TOKENIZER.name: hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()}
    for split, rows in data.items():
        path = OUTPUT / f'{split}.jsonl'
        path.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows), encoding='utf8')
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(splits=reports, sha256=hashes)
    text = json.dumps(report, indent=2) + '\n'
    (OUTPUT / 'manifest.json').write_text(text, encoding='utf8')
    print(text, end='')


if __name__ == '__main__':
    main()
