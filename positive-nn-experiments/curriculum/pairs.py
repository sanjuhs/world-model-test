"""Handwritten matched examples. Swap a single variable and keep the question fixed."""

# Each split has its own names and wording. Keep the answer vocabulary shared.
NAMES = {
    'train': 'Ada Leo Oliver Tina Priya Ben Lily Mary Noor Anna Luis Daniel Grace Max Amy Tom Raj Kim Eve Mina Omar Alex Jade June Finn Eli Zoe Ella Arjun Nina Kai Ava'.split(),
    'val': 'Nell Pablo Daisy Asha Ken Isabel Cody Jaya'.split(),
    'test': 'Maya Arun Theo Luna Lucy Isha Paul Tess'.split(),
}
ITEMS = 'pear apple peach plum lemon carrot potato mango banana cucumber cherry onion orange tomato fig pickle pumpkin melon'.split()
COLORS = 'blue green red white purple pink yellow brown'.split()
BAGS = 'basket box bag bucket case bowl'.split()


def make(rng, stage, split):
    """Return a contrast pair. Labels come from roles, never the text of a model response."""
    a, b = rng.sample(NAMES[split], 2)
    x, y = rng.sample(ITEMS, 2)
    c, d = rng.sample(COLORS, 2)
    bag = rng.choice(BAGS)
    i = ('train', 'val', 'test').index(split)
    order = rng.randrange(2)
    rows = []
    for rev in (False, True):
        first, second = (b, a) if rev else (a, b)
        facts = dict(people=[a, b], roles=[first, second], items=[x, y],
                     colors=[c, d], container=bag, order=order)
        if stage == 1:
            task = 'identify_item'
            parts = [f'{first} kept the {x}.', f'{second} kept the {y}.']
            context = ' '.join(parts[::1-2*order])
            question = [f'What did {a} keep?', f'Which food did {a} keep?',
                        f'What was {a} keeping?'][i]
            answer = x if first == a else y
        elif stage == 2:
            task = 'find_container'
            parts = [f'{first} had a {c} {bag}.', f'{second} had a {d} {bag}.']
            context = ' '.join(parts[::1-2*order]) + f' {a} put the {x} in their own {bag}.'
            question = [f'What color was the {bag} with the {x}?',
                        f'Which color marked the {bag} holding the {x}?',
                        f'What was the color of the {bag} that held the {x}?'][i]
            answer = c if first == a else d
        elif stage == 3:
            task = 'preference_evidence'
            parts = [f'{first} likes the {x}.', f'{second} dislikes the {x}.']
            context = f'The {y} and the {x} were on the lunch table. ' + ' '.join(parts[::1-2*order])
            question = [f'Does {a} like the {x}?', f'Is the {x} a food {a} likes?',
                        f'Would {a} say they like the {x}?'][i]
            answer = 'yes' if first == a else 'no'
        else:
            task = 'belief_location'
            context = (f'{a} and {b} saw the {x} in the {c} {bag}. '
                       f'{first} left the room. {second} moved the {x} to the {d} {bag}. '
                       f'{first} did not see the move and nobody told them.')
            question = [f'What color {bag} does {a} think holds the {x}?',
                        f'Which {bag} does {a} believe the {x} is in? Give its color.',
                        f'In the mind of {a}, what is the color of the {bag} holding the {x}?'][i]
            answer = c if first == a else d
        rows.append(dict(task=task, template=f'{split}_pair_{task}', context=context,
                         question=question, answer=answer, facts=facts))
    return rows
