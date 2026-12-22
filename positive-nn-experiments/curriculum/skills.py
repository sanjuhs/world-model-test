"""Short, reproducible skill exercises. Only the caller's RNG is consumed."""
from itertools import product
from random import Random
from string import ascii_uppercase

_NAMES = {
    "train": """Ada Anne Ben Bo Cleo Dan Dee Eli Eva Finn Gabe Hana Hugo Ivy Jay
        Jin Jo Kai Leo Lia Lily Lou Max Mia Mona Ned Nico Nina Noah Omar Pia Priya
        Ravi Rose Rui Sid Tina Uma Yara Zara Zoe Tom Amy Mary Molly Mina""".split(),
    "val": "Bea Nell Dora Ken Ron Vera Ivan Mabel Cody Jade Abel Jaya".split(),
    "test": "Tess Oscar Felix Mira Gus Seth Greg Ruby Remy Paul Luna Isha".split(),
}
# Regular plurals, consonant sounds. These objects can be counted and carried.
_ITEMS = """ball bead bell block book button card coin shell cup drum flag
flower fork hat key marble mug pen pencil pin ring rock ribbon sock
spoon stamp star stick stone token toy wheel""".split()
_COLORS = "red green blue gold pink black white brown purple yellow gray".split()
_PLACES = """hall kitchen bedroom garden yard attic shed garage library park
classroom playroom studio gym shop barn bakery workshop office cabin cellar""".split()
_WORDS = _ITEMS + _COLORS + """ant bird boat box bus cake car cat cloud dog duck
ear egg fish frog goat hand home ice jam kite lamp leaf lion moon nest nose
owl pear pig plum pool rain road seed ship shoe snow sun tree van wind zoo""".split()
_COMPASS = ("north", "east", "south", "west")
_SPLITS = ("train", "val", "test")


def _fold(a, b):
    """Keep every unordered pair in one split, even across operations."""
    lo, hi = sorted((a, b))
    bucket = (3 * lo + 11 * hi + 7 * lo * hi) % 17
    return "train" if bucket < 11 else "val" if bucket < 14 else "test"


def _operand_banks():
    banks = {s: {op: [] for op in ("+", "-", "*", "compare", "+-", "-+")}
             for s in _SPLITS}
    for a, b in product(range(1, 21), repeat=2):
        split = _fold(a, b)
        bank = banks[split]
        if a != b:
            bank["compare"].append((a, b))
        if 2 <= a <= 10 and 2 <= b <= 10:
            bank["*"].append((a, b))
        if b > 10:
            continue
        if a + b <= 20:
            bank["+"].append((a, b))
        if a >= b:
            bank["-"].append((a, b))
        # Both calculations in a two-step exercise must belong to this split.
        for op, sign in (("+-", 1), ("-+", -1)):
            subtotal = a + sign * b
            for c in range(1, 11):
                if (subtotal > 0 and subtotal - sign * c >= 0 and b != c
                        and _fold(subtotal, c) == split):
                    bank[op].append((a, b, c))
    return banks


_BANK = _operand_banks()


def _sample(rng, split, task, answer, facts, phrases):
    # Each pair is (context, question). Reserve whole phrasings for evaluation.
    i = rng.randrange(2) if split == "train" else (2 if split == "val" else 3)
    context, question = phrases[i]
    return dict(task=task, context=context, question=question, answer=str(answer),
                facts=facts, template=f"{split}_{task}_{i}")


def _literacy(rng, split, task):
    name = rng.choice(_NAMES[split])
    color = rng.choice(_COLORS)
    if task in ("number_order", "alphabet"):
        # Hold out anchors as well as phrasings. Avoid ambiguous wraparound.
        letters = task == "alphabet"
        pool = ascii_uppercase if letters else tuple(map(str, range(31)))
        choices = [i for i in range(1 if letters else 2, len(pool) - 1) if _fold(i, i) == split]
        i = rng.choice(choices)
        offset = rng.choice((-1, 1))
        anchor = pool[i]
        kind, order = ("letter", "alphabet") if letters else ("number", "counting order")
        side, step = ("before", "back") if offset < 0 else ("after", "forward")
        return _sample(rng, split, task, pool[i + offset], dict(anchor=anchor, offset=offset), [
            (f"{name} points to {anchor} on a {color} chart.",
             f"Which {kind} comes just {side} {anchor} in the {order}?"),
            (f"{name} puts a {color} mark on {anchor}.",
             f"In the {order}, what {kind} is right {side} the mark?"),
            (f"On a {color} board, {name} starts at {anchor} and moves one step {step} in the {order}.",
             f"Which {kind} does {name} reach?"),
            (f"{name} picks a {color} card marked {anchor}.",
             f"Which {kind} is immediately {side} the one on the card in the {order}?"),
        ])
    word = rng.choice(_WORDS)
    if task == "spelling":
        return _sample(rng, split, task, " ".join(word), dict(word=word), [
            (f"{name} writes '{word}' on a {color} card.", "How do you spell this word with spaces between letters?"),
            (f"{name} uses a {color} pen to write '{word}'.", f"How does {name} spell it, one letter at a time?"),
            (f"The {color} sign that {name} reads says '{word}'.", "What are its letters in order, separated by spaces?"),
            (f"On the {color} page, {name} sees the word '{word}'.", "What are the letters from left to right, with a space between them?"),
        ])
    edge = rng.choice(("first", "last"))
    return _sample(rng, split, task, word[0 if edge == "first" else -1], dict(word=word, edge=edge), [
        (f"{name} writes '{word}' in {color}.", f"What is the {edge} letter of the word?"),
        (f"The word on the {color} card is '{word}'.", f"Which letter should {name} read {edge}?"),
        (f"{name} finds '{word}' on a {color} label.", f"Which letter appears {edge} on the label?"),
        (f"{name} copies '{word}' onto a {color} page.", f"Which letter comes {edge} in the copied word?"),
    ])


def _count(rng, split, task):
    name, obj = rng.choice(_NAMES[split]), rng.choice(_ITEMS)
    colors = rng.sample(_COLORS, rng.randint(2, 8))
    pieces = [f"a {color} {obj}" for color in colors]
    listing = ", ".join(pieces[:-1]) + " and " + pieces[-1]
    return _sample(rng, split, task, len(colors), dict(item=obj, colors=colors), [
        (f"{name} has {listing}.", f"How many {obj}s does {name} have?"),
        (f"{name} packs {listing} in a bag.", f"How many {obj}s are in the bag?"),
        (f"On a tray, {name} sees {listing}.", f"Count the {obj}s on the tray. How many are there?"),
        (f"For a game, {name} picks {listing}.", f"What is the total number of {obj}s picked?"),
    ])


def _arithmetic(rng, split, task):
    op = {"addition": "+", "subtraction": "-", "multiplication": "*",
          "comparison": "compare"}.get(task)
    if op is None:
        op = rng.choice(("+-", "-+"))
    operands = _BANK[split][op]
    a, b, *rest = rng.choice(operands)
    name, other = rng.sample(_NAMES[split], 2)
    obj = rng.choice(_ITEMS)
    facts = dict(operation=op, operands=[a, b, *rest], item=obj, name=name)

    def amount(n):
        return f"{n} {obj}" + ("s" if n != 1 else "")

    if op == "*":
        group = rng.choice(("bag", "bin", "basket"))
        return _sample(rng, split, task, a * b, facts, [
            (f"{name} fills {a} {group}s with {b} {obj}s each.", f"How many {obj}s are there in all?"),
            (f"{name} makes {a} groups of {b} {obj}s.", f"How many {obj}s did {name} use?"),
            (f"In each of {a} {group}s, {name} puts {b} {obj}s.", f"What is the total number of {obj}s?"),
            (f"Each {group} holds {b} {obj}s. {name} has {a} such {group}s.", f"How many {obj}s does that make altogether?"),
        ])
    if op == "compare":
        side = rng.choice(("more", "fewer"))
        answer = name if (a > b) == (side == "more") else other
        facts.update(other=other, side=side)
        return _sample(rng, split, task, answer, facts, [
            (f"{name} has {amount(a)}. {other} has {amount(b)}.", f"Who has {side} {obj}s?"),
            (f"{name} collects {amount(a)} and {other} collects {amount(b)}.", f"Who collected {side}?"),
            (f"At a fair, {name} wins {amount(a)} while {other} wins {amount(b)}.", f"Which child won {side} {obj}s?"),
            (f"Two friends count their {obj}s. {name} counts {a} and {other} counts {b}.", f"Whose collection has {side} {obj}s?"),
        ])
    # Every event changes only the named child's collection.
    def event(sign, n):
        return f"gets {n} more" if sign == "+" else f"gives away {n}"

    actions = event(op[0], b)
    answer = a + (b if op[0] == "+" else -b)
    if rest:
        actions += " and then " + event(op[1], rest[0])
        answer += rest[0] if op[1] == "+" else -rest[0]
    return _sample(rng, split, task, answer, facts, [
        (f"{name} has {amount(a)}. Then {name} {actions}.", f"How many {obj}s does {name} have now?"),
        (f"{name} starts with {amount(a)} and {actions}.", f"How many {obj}s does {name} end up with?"),
        (f"At first, {name} owns {amount(a)}. At the fair, {name} {actions}.", f"What is the final number of {obj}s that {name} owns?"),
        (f"Before lunch, {name} has {amount(a)}. After lunch, {name} {actions}.", f"Count the {obj}s {name} has at the end. How many are there?"),
    ])


def _location(rng, split, task):
    name = rng.choice(_NAMES[split])
    x, y = rng.sample(_ITEMS, 2)
    a, b, c = rng.sample(_PLACES, 3)
    target = rng.choice((x, y))
    moved = rng.choice((x, y)) if task == "place_change" else None
    moves = [[moved, c]] if moved else []
    facts = dict(start={x: a, y: b}, moves=moves, target=target)
    final = {**facts["start"], **dict(moves)}
    phrases = [
        (f"{name} leaves a {x} in the {a} and a {y} in the {b}.",
         f" Then {name} moves the {moved} to the {c}.", f"Where is the {target} now?"),
        (f"The {x} is in the {a}. The {y} is in the {b}.",
         f" {name} takes the {moved} to the {c}.", f"Where can {name} find the {target}?"),
        (f"In the {a}, {name} puts a {x}. In the {b}, {name} puts a {y}.",
         f" Later the {moved} is moved to the {c}.", f"Which place holds the {target} at the end?"),
        (f"{name} keeps a {x} in the {a}. A {y} sits in the {b}.",
         f" By noon, {name} has put the {moved} in the {c}.", f"What is the final location of the {target}?"),
    ]
    return _sample(rng, split, task, final[target], facts,
                   [(start + (update if moves else ""), q) for start, update, q in phrases])


def _directions(rng, split, task):
    name, place = rng.choice(_NAMES[split]), rng.choice(_PLACES)
    compass = rng.randrange(4)
    start = _COMPASS[compass]
    turn = rng.choice(("left", "right"))
    answer = _COMPASS[(compass + (1 if turn == "right" else -1)) % 4]
    return _sample(rng, split, task, answer, dict(start=start, turn=turn), [
        (f"In the {place}, {name} faces {start} and makes a quarter turn to the {turn}.", f"Which way is {name} facing now?"),
        (f"{name} looks {start} in the {place}. Then {name} turns 90 degrees to the {turn}.", "What is the new compass direction?"),
        (f"On a walk near the {place}, {name} faces {start} and turns 90 degrees to the {turn}.", f"Which direction does {name} face after the turn?"),
        (f"{name} stands in the {place} facing {start}. One quarter turn to the {turn} follows.", f"At the end, which way does {name} face?"),
    ])


def _reasoning(rng, split, task):
    order = rng.sample(_NAMES[split], 3)  # shortest to tallest
    goal = rng.choice(("tallest", "shortest"))
    clues = []
    for low, high in zip(order, order[1:]):
        clues.append(rng.choice((f"{high} is taller than {low}.", f"{low} is shorter than {high}.")))
    rng.shuffle(clues)
    clues = " ".join(clues)
    answer = order[-1] if goal == "tallest" else order[0]
    return _sample(rng, split, task, answer, dict(shortest_to_tallest=order, goal=goal), [
        (clues, f"Who is the {goal} of the three?"),
        (f"Three friends compare heights. {clues}", f"Which friend is {goal}?"),
        (f"The teacher measures three children. {clues}", f"Which child is the {goal}?"),
        (f"Three players line up by height. {clues}", f"Of these players, which one is the {goal}?"),
    ])


_TASKS = {
    1: (("letter", _literacy), ("spelling", _literacy), ("alphabet", _literacy),
        ("number_order", _literacy), ("counting", _count)),
    2: (("addition", _arithmetic), ("subtraction", _arithmetic), ("object_location", _location)),
    3: (("multiplication", _arithmetic), ("comparison", _arithmetic), ("directions", _directions)),
    4: (("multistep_arithmetic", _arithmetic), ("place_change", _location), ("reasoning", _reasoning)),
}


def generate(rng: Random, stage: int, split: str) -> dict:
    """Draw a skill uniformly, then generate one example with replacement."""
    if split not in _SPLITS or stage not in _TASKS:
        raise ValueError("Expected stage 1–4 and split train, val or test")
    task, build = rng.choice(_TASKS[stage])
    return build(rng, split, task)
