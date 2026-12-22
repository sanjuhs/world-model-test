"""Number sense through elementary word problems, with exact string answers.

Use the same split function as the smaller arithmetic curriculum. A pair and
its reversal stay together. Every step of a worked sequence belongs to one
split. Single number names intentionally recur across different prompt forms.
"""
from math import gcd
from random import Random

from .skills import _COLORS, _NAMES, _SPLITS, _fold, _sample

_WORDS = """zero one two three four five six seven eight nine ten eleven
twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty""".split()
_ITEMS = "cards beads coins buttons stickers stamps pencils shells tokens marbles blocks pins".split()
_UNITS = (
    ("meters", "centimeters", 100, "The ribbon measures"),
    ("kilometers", "meters", 1000, "The trail runs for"),
    ("liters", "milliliters", 1000, "A tank holds"),
    ("kilograms", "grams", 1000, "The clay weighs"),
    ("hours", "minutes", 60, "A trip lasts"),
    ("minutes", "seconds", 60, "The song lasts"),
)
_TASKS = {
    1: ("word", "numeral", "order"),
    2: ("place_digit", "place_value", "build_number", "inequality"),
    3: ("sharing", "division", "pattern"),
    4: ("simplify", "fraction_of", "unit", "two_step"),
}


def _banks():
    banks = {s: {task: [] for task in ("order", "place", "inequality", "share",
                                       "pattern", "simplify", "fraction_of", "unit",
                                       "two_step")} for s in _SPLITS}

    def put(key, data, first, *remaining):
        split = _fold(*first)
        if all(_fold(*pair) == split for pair in remaining):
            banks[split][key].append(data)

    for a in range(21):
        for b in range(21):
            if a != b:
                put("order", (a, b), (a, b))
    for n in range(10, 100):
        put("place", n, divmod(n, 10))
        for m in range(10, 100):
            if n != m:
                put("inequality", (n, m), (n, m))
    for groups in range(2, 13):
        for size in range(11, 41):
            total = size * groups
            if total > 30:
                put("share", (total, groups), (total, groups))
        for size in range(31, 61):
            total = size * groups
            # Eligible second operands per first step, without costly rejection.
            split = _fold(groups, size)
            changes = [n for n in range(3, 51) if _fold(total, n) == split]
            if changes:
                banks[split]["two_step"].append((groups, size, changes))
    for a in range(31, 160):
        for step in range(2, 16):
            for delta in (-step, step):
                if a + 3 * delta > 30:
                    put("pattern", (a, delta), (a, step), (a + delta, step), (a + 2 * delta, step))
    for d in range(2, 61):
        for n in range(1, d):
            factor = gcd(n, d)
            if factor > 1:
                put("simplify", (n, d), (n, d))
            elif d <= 16:
                for size in range(11, 41):
                    total = size * d
                    if total > 30:
                        put("fraction_of", (n, d, total), (n, d), (total, d), (size, n))
    for units in _UNITS:
        for n in range(2, 20):
            put("unit", (n, *units), (n, units[2]))
    return banks


_BANK = _banks()


def generate(rng: Random, stage: int, split: str) -> dict:
    """Draw a task uniformly. All choices come from the supplied RNG."""
    if stage not in _TASKS or split not in _SPLITS:
        raise ValueError("Expected stage 1-4 and split train, val or test")
    task = rng.choice(_TASKS[stage])
    name = rng.choice(_NAMES[split])
    color = rng.choice(_COLORS)
    item = rng.choice(_ITEMS)
    bank = _BANK[split]

    def row(answer, facts, *phrases):
        return _sample(rng, split, "num_" + task, answer, facts, phrases)

    if task in ("word", "numeral"):
        n = rng.randrange(len(_WORDS))
        to_word = task == "word"
        shown, answer = (str(n), _WORDS[n]) if to_word else (_WORDS[n], str(n))
        form = "in words" if to_word else "in digits"
        return row(answer, dict(number=n),
                   (f"{name} sees {shown} on a {color} card.", f"How do you write that number {form}?"),
                   (f"{name} copies {shown} in {color} ink.", f"What is the same number {form}?"),
                   (f"A {color} sign reads {shown}.", f"How should {name} copy the number {form}?"),
                   (f"On a {color} page, {name} points to {shown}.", f"How is the number on the page written {form}?"))
    if task == "order":
        x, y = rng.choice(bank[task])
        side = rng.choice(("smaller", "larger"))
        answer = min(x, y) if side == "smaller" else max(x, y)
        return row(answer, dict(numbers=[x, y], side=side),
                   (f"{name} writes {x} and {y} in {color} ink.", f"Which number is {side}?"),
                   (f"{name} has two {color} cards marked {x} and {y}.", f"What is the {side} number?"),
                   (f"A {color} chart shows {x} beside {y}.", f"Which is the {side} of the two numbers?"),
                   (f"{name} puts {x} and {y} on a {color} board.", f"Which number has the {side} value?"))
    if task == "inequality":
        x, y = rng.choice(bank[task])
        relation = rng.choice(("less than", "greater than"))
        answer = "yes" if (x < y) == (relation == "less than") else "no"
        return row(answer, dict(numbers=[x, y], relation=relation),
                   (f"{name} compares two numbers on a {color} card.", f"Is {x} {relation} {y}?"),
                   (f"{name} writes in {color} ink that {x} is {relation} {y}.", "Is this true?"),
                   (f"The rule on a {color} sign says a number must be {relation} {y}.", f"Does {x} meet this rule?"),
                   (f"{name} needs a number {relation} {y} for a game.", f"Will the {color} card marked {x} work?"))
    if stage == 2:
        n = rng.choice(bank["place"])
        tens, ones = divmod(n, 10)
        if task == "build_number":
            groups = f"{tens} ten{'s' if tens != 1 else ''} and {ones} one{'s' if ones != 1 else ''}"
            return row(n, dict(tens=tens, ones=ones),
                       (f"{name} counts {color} blocks in groups of ten.", f"What number is {groups}?"),
                       (f"{name} draws {groups} in {color}.", "How many units does the drawing show?"),
                       (f"A {color} chart shows {groups}.", f"What number should {name} write?"),
                       (f"{name} sorts {color} beads and counts {groups}.", "How many beads are there?"))
        place = rng.choice(("tens", "ones"))
        is_tens = place == "tens"
        digit = tens if is_tens else ones
        answer = digit * 10 if is_tens and task == "place_value" else digit
        target = "digit" if task == "place_digit" else "value of the digit"
        return row(answer, dict(number=n, place=place),
                   (f"{name} writes {n} on a {color} board.", f"What is the {target} in the {place} place?"),
                   (f"A {color} card shows {n}.", f"In the {place} place, what is the {target}?"),
                   (f"{name} underlines the {place} digit of {n} in {color}.", f"What is the {target} in the underlined place?"),
                   (f"On a {color} label, {name} sees {n}.", f"Looking at the {place} place, what is the {target}?"))
    if task in ("sharing", "division"):
        total, groups = rng.choice(bank["share"])
        facts = dict(total=total, groups=groups)
        if task == "sharing":
            return row(total // groups, facts,
                       (f"{name} shares {total} {item} equally among {groups} children.", "How many does each child get?"),
                       (f"{name} divides {total} {item} evenly into {groups} bags.", f"How many {item} go in each bag?"),
                       (f"{name} gives each of {groups} teams an equal share of {total} {item}.", f"How many {item} does one team get?"),
                       (f"{name} uses all {total} {item} to make {groups} equal piles.", f"What is the number of {item} in one pile?"))
        return row(total // groups, facts,
                   (f"{name} packs all {total} {item} into bags of {groups} each.", "How many bags does that fill?"),
                   (f"{name} lays out {total} {item}, with {groups} per row.", "How many rows are there?"),
                   (f"Each child gets {groups} {item}. {name} hands out all {total} {item}.", f"How many children get {item}?"),
                   (f"{name} fills boxes with {groups} {item} each until all {total} are packed.", "How many boxes are full?"))
    if task == "pattern":
        start, delta = rng.choice(bank[task])
        seq = [start + i * delta for i in range(3)]
        shown = ", ".join(map(str, seq))
        rule = f"add {delta}" if delta > 0 else f"subtract {-delta}"
        return row(seq[-1] + delta, dict(sequence=seq, step=delta),
                   (f"{name} writes {shown} in {color}. The rule is to {rule} each time.", "What number comes next?"),
                   (f"On a {color} card, {name} reads {shown}. The rule says to {rule}.", "What is the next number?"),
                   (f"To count like {name}, {rule} each time. The numbers so far are {shown}.", "Which number follows?"),
                   (f"{name} must {rule} at every step. The {color} board shows {shown}.", "What should go in the fourth spot?"))
    if task == "simplify":
        n, d = rng.choice(bank[task])
        factor = gcd(n, d)
        return row(f"{n // factor}/{d // factor}", dict(numerator=n, denominator=d),
                   (f"{name} writes {n}/{d} in {color} ink.", "What is this fraction in simplest form?"),
                   (f"The fraction on a {color} card is {n}/{d}.", f"How can {name} write it in lowest terms?"),
                   (f"{name} sees {n}/{d} on the board.", "Which fraction has the same value and the smallest positive denominator?"),
                   (f"A {color} page shows the fraction {n}/{d}.", "What is the fully reduced fraction?"))
    if task == "fraction_of":
        n, d, total = rng.choice(bank[task])
        return row(total // d * n, dict(numerator=n, denominator=d, total=total),
                   (f"{name} has {total} {item}. Exactly {n}/{d} of them are {color}.", f"How many {item} are {color}?"),
                   (f"{name} gives away {n}/{d} of a set of {total} {item}.", f"How many {item} did {name} give away?"),
                   (f"Of {total} {item}, {name} puts {n}/{d} in a {color} bag.", f"How many of these {item} go into the bag?"),
                   (f"The class has {total} {item}. The share for {name} is {n}/{d} of the total.", f"How many {item} belong to {name}?"))
    if task == "unit":
        count, unit, smaller, factor, subject = rng.choice(bank[task])
        return row(count * factor, dict(count=count, unit=unit, target=smaller, factor=factor),
                   (f"{subject} {count} {unit}.", f"How many {smaller} should {name} record?"),
                   (f"{name} writes {count} {unit} in {color} ink.", f"What is this amount in {smaller}?"),
                   (f"{name} reads {count} {unit} on a {color} chart.", f"How many {smaller} equal this amount?"),
                   (f"The {color} card asks {name} to convert {count} {unit} into {smaller}.", f"What number of {smaller} should {name} write?"))
    groups, size, options = rng.choice(bank["two_step"])
    change = rng.choice(options)
    total = groups * size
    return row(total - change, dict(groups=groups, size=size, removed=change),
               (f"{name} buys {groups} packs of {size} {item} each and gives away {change} {item}.", f"How many {item} are left?"),
               (f"Each of {groups} bags holds {size} {item}. {name} takes {change} {item} in all from the bags.", f"How many {item} remain in all the bags together?"),
               (f"{name} needs {change} {item} for a game. There are {groups} boxes of {size} {item} each.", f"How many {item} will be left after taking just enough for the game?"),
               (f"A club starts with {groups} teams. Each team brings {size} {item}. The club sells {change} of these {item}.", f"How many of the {item} brought by the teams are still at the club?"))
