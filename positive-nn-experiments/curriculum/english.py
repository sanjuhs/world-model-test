"""English lessons with exact answers, including closed-choice interpretations.

Each split has its own speakers and question frames. Similes transfer to new
subjects. The final stage holds out entire families of figurative descriptions.
"""

from random import Random

from .language import _NAMES

_SPLITS = ("train", "val", "test")
_NUMBERS = "two three four five six seven eight nine".split()
_REGULAR = (
    "apple orange egg onion apricot acorn elephant owl ant eagle airplane "
    "umbrella unicorn uniform hourglass pear plum carrot banana lemon grape "
    "book spoon cup kite sock bell boat ball coat hat drum toy key desk shoe "
    "bag star basket jacket lamp pillow cookie"
).split()
_PLURALS = {noun: noun + "s" for noun in _REGULAR}
_PLURALS.update(box="boxes", dish="dishes", brush="brushes", peach="peaches",
                bus="buses", cherry="cherries", berry="berries", baby="babies",
                leaf="leaves", mouse="mice", goose="geese", sheep="sheep",
                child="children", hourglass="hourglasses")
_DESCRIPTORS = ("", "", "big ", "small ", "old ", "tiny ", "enormous ", "odd ")


def _article(phrase):
    # The initial sound belongs to the next word, which can be an adjective.
    word = phrase.split()[0]
    if word in ("uniform", "unicorn"):
        return "a"
    return "an" if word == "hourglass" or word[0] in "aeiou" else "a"


def _choices(rng, *options):
    return " or ".join(rng.sample(options, len(options)))


def _row(split, task, context, question, answer, **facts):
    return dict(task="eng_" + task, context=context, question=question, answer=answer,
                facts=facts, template=f"{split}_eng_{task}")


def _forms(rng, split, i, a, b):
    other, noun = rng.sample(tuple(_PLURALS), 2)
    first = f"{_article(other)} {other}"
    if rng.randrange(2):
        phrase = rng.choice(_DESCRIPTORS) + noun
        if noun == "apple" and rng.randrange(2):
            phrase = rng.choice(("red", "green", "yellow")) + " apple"
        second = f"___ {phrase}"
        task, answer = "article", _article(phrase)
        options = _choices(rng, "a", "an")
        question = (f"Which word fits the blank, {options}?",
                    f"Which article goes in the gap, {options}?",
                    f"Should the missing word be {options}?")[i]
        facts = dict(noun=noun, phrase=phrase)
    else:
        count = rng.choice(_NUMBERS)
        second = count + " ___"
        task, answer = "plural", _PLURALS[noun]
        question = (f'What is the plural of "{noun}" for the blank?',
                    f'How do you write "{noun}" here to mean more than one?',
                    f'Which form of "{noun}" belongs in the gap?')[i]
        facts = dict(noun=noun, count=count)
    left, right = rng.sample((first, second), 2)
    context = (f"{a} drew {left} and {right} for {b}.",
               f"{b} showed {a} a picture of {left} beside {right}.",
               f"In a book, {a} and {b} saw {left} and {right}.")[i]
    return _row(split, task, context, question, answer, **facts)


# Each unit really can hold or measure that food. All units have regular plurals.
_AMOUNTS = {
    "rice": ("cup", "bag", "bowl"), "milk": ("cup", "jug", "bottle"),
    "water": ("cup", "jug", "bottle"), "flour": ("cup", "bag", "spoonful"),
    "honey": ("jar", "spoonful"), "oatmeal": ("bowl", "cup", "spoonful"),
    "juice": ("cup", "jug", "bottle"), "soup": ("cup", "bowl", "pot"),
    "bread": ("slice", "piece"), "cheese": ("slice", "piece", "block"),
    "butter": ("spoonful", "stick"), "jam": ("jar", "spoonful"),
    "yogurt": ("cup", "bowl", "spoonful"), "salt": ("bag", "spoonful"),
}
_FOODS = "apple orange egg onion apricot peach cherry carrot pear plum banana grape lemon cookie".split()


def _amounts(rng, split, i, a, b):
    mass = rng.choice(tuple(_AMOUNTS))
    unit = rng.choice(_AMOUNTS[mass])
    count = _PLURALS[rng.choice(_FOODS)]
    n, m = rng.sample(_NUMBERS[:4], 2)
    left, right = rng.sample((f"{n} {unit}s of {mass}", f"{m} {count}"), 2)
    context = (f"{a} and {b} have {left} and {right} in the kitchen.",
               f"{a} shows {b} a list. It says {left} and {right}.",
               f"{b} and {a} find {left} and {right} on the table.")[i]
    task = rng.choice(("quantity", "quantity", "noun_kind", "unit"))
    target = rng.choice((mass, mass, count, f"{unit}s"))
    if task == "unit":
        target = mass
        foil = rng.choice([u for u in _AMOUNTS[mass] if u != unit])
        opts = _choices(rng, unit + "s", foil + "s")
        question = (f"Which units did they use for the {mass}, {opts}?",
                    f"Which units appear beside the {mass}, {opts}?",
                    f"Did they measure the {mass} in {opts}?")[i]
        answer = unit + "s"
    elif task == "noun_kind":
        opts = _choices(rng, "a mass noun", "a count noun")
        question = (f'Is "{target}" {opts} here?', f'Which label fits "{target}" here, {opts}?',
                    f'In this sentence, is "{target}" {opts}?')[i]
        answer = "mass noun" if target == mass else "count noun"
    else:
        slots = f"{unit}s of {mass}" if target == unit + "s" else target
        context += f' {a} asks, "How ___ {slots} do we have?"'
        opts = _choices(rng, "much", "many")
        question = (f"Which word belongs in the blank, {opts}?",
                    f"Should {a} say {opts} in the gap?", f"What word completes the question, {opts}?")[i]
        answer = "much" if target == mass else "many"
    return _row(split, task, context, question, answer, mass=mass, unit=unit,
                count=count, target=target, unit_count=n, item_count=m)


# Train, validation and test subjects, followed by matching literal and
# figurative predicates, a shared property, an incompatible foil and the image.
_SIMILES = (
    (("green apple", "yellow apple", "red apple"), "has a round shape", "is as round as a ball", "round", "square", "ball"),
    (("pillow", "blanket", "sweater"), "feels soft", "feels like a cloud", "soft", "hard", "cloud"),
    (("pebble", "tile", "plate"), "has a smooth surface", "is as smooth as glass", "smooth", "rough", "glass"),
    (("lemonade", "milk", "juice"), "feels very cold", "is as cold as ice", "cold", "hot", "ice"),
    (("ripe pear", "peach", "mango"), "tastes very sweet", "is as sweet as honey", "sweet", "bitter", "honey"),
    (("train", "truck", "drum"), "makes a loud sound", "booms like thunder", "loud", "quiet", "thunder"),
    (("paper boat", "dry leaf", "paper hat"), "weighs very little", "is as light as a feather", "light", "heavy", "feather"),
    (("rabbit", "dog", "pony"), "runs very fast", "runs like the wind", "fast", "slow", "wind"),
    (("bike", "wagon", "cart"), "moves slowly", "moves like a snail", "slow", "fast", "snail"),
    (("ribbon", "scarf", "curtain"), "is bright yellow", "is as yellow as a lemon", "yellow", "blue", "lemon"),
    (("path", "wall", "tree bark"), "feels rough", "feels like sandpaper", "rough", "smooth", "sandpaper"),
    (("button", "bead", "marble"), "is tiny", "is as small as a pea", "small", "huge", "pea"),
    (("cat", "fox", "kitten"), "walks very quietly", "is as quiet as a mouse", "quiet", "noisy", "mouse"),
    (("coin", "bell", "key"), "shines brightly", "shines like a star", "shiny", "dull", "star"),
    (("bag", "box", "suitcase"), "is hard to lift", "is as heavy as a rock", "heavy", "light", "rock"),
)


def _lines(rng, a, line_a, b, line_b):
    lines = rng.sample((f'{a} said, "{line_a}."', f'{b} said, "{line_b}."'), 2)
    return " ".join(lines)


def _simile(rng, split, i, a, b):
    main, other = rng.sample(_SIMILES, 2)
    topics, plain, simile, prop, foil, image = main
    topic = topics[i]
    task = rng.choice(("simile", "simile", "property", "comparison"))
    figurative = task != "simile" or bool(rng.randrange(2))
    target = f"The {topic} {simile if figurative else plain}"
    distractor = f"The {other[0][i]} {rng.choice(other[1:3])}"
    context = _lines(rng, a, target, b, distractor)
    if task == "simile":
        opts = _choices(rng, "a simile", "a literal description")
        question = (f"Did {a} use {opts}?", f"Is the line about the {topic} {opts}?",
                    f"Which fits what {a} said, {opts}?")[i]
        answer = "simile" if figurative else "literal description"
    elif task == "property":
        opts = _choices(rng, prop, foil)
        question = (f"Which word describes both things in {a}'s comparison, {opts}?",
                    f"Which quality is shared in the simile about the {topic}, {opts}?",
                    f"What are both things like in {a}'s simile, {opts}?")[i]
        answer = prop
    else:
        question = (f"What does {a} compare the {topic} to?", f"What is the {topic} compared with?",
                    f"What does {a} say the {topic} is like?")[i]
        answer = image
    return _row(split, task, context, question, answer, speaker=a, subject=topic,
                line=target, figurative=figurative, property=prop, image=image)


# Each topic offers a fact, a metaphor and a deliberately impossible exaggeration.
# The two short glosses are contrasting options, never open-ended writing targets.
_FIGURES = {
    "train": (
        ("The sun feels warm", "The sun is a golden coin", "The sun is so bright I can see it through my closed book",
         "round and golden", "very bright"),
        ("My bag has two straps", "My bag is a little house for my books", "My bag weighs a million tons",
         "holds my books", "very heavy"),
        ("The soup is in a bowl", "The soup is a warm blanket for my tummy", "There is enough soup here to fill the ocean",
         "warm and comforting", "a huge amount"),
        ("My puppy likes walks", "My puppy is my shadow", "My puppy can run around the world in a second",
         "follows me closely", "very fast"),
        ("The stars shine at night", "The stars are diamonds in the sky", "I counted a trillion stars in one minute",
         "bright and sparkling", "a great many"),
        ("The crowd filled the room", "The crowd was a sea of faces", "The crowd cheered so loudly the moon shook",
         "packed with people", "very loud"),
        ("The snow fell last night", "The snow was a white blanket on the grass", "The snow was piled up to the moon",
         "covering the ground", "very deep"),
        ("My clock has two hands", "My clock is a little drummer", "My clock takes a hundred years to tick",
         "makes a steady beat", "seems very slow"),
        ("The road goes past our house", "The road is a gray ribbon", "The road goes on for a million miles",
         "narrow and gray", "very long"),
        ("The tree has green leaves", "The tree is an umbrella for the birds", "The tree is tall enough to tickle the moon",
         "gives shelter", "very tall"),
        ("My brother sings in the morning", "My brother is a songbird", "My brother sang a million songs before breakfast",
         "sings sweetly", "sings a lot"),
        ("The lake has water in it", "The lake is a mirror", "The lake is so deep it reaches the center of the earth",
         "reflects what is above it", "very deep"),
    ),
    "val": (
        ("The clouds moved past the sun", "The clouds were pillows in the sky", "The clouds carried a million oceans of rain",
         "soft and fluffy", "full of rain"),
        ("The baby smiled at me", "The baby is our sunshine", "The baby cried so loudly that the stars shook",
         "brings us joy", "very loud"),
        ("The river runs past a farm", "The river is a silver snake", "The river runs faster than a rocket",
         "shiny and winding", "very fast"),
        ("The school bell rang at noon", "The school bell was a rooster waking us up", "The school bell rang for a thousand years",
         "got our attention", "lasted a long time"),
    ),
    "test": (
        ("The apple has a stem", "The apple is a little green ball", "The apple is big enough to feed the whole world",
         "round and green", "very large"),
        ("My sister plays outside", "My sister is a busy bee", "My sister jumped so high she landed on the moon",
         "always doing things", "a very high jump"),
        ("The moon rose over the hill", "The moon was a lantern in the sky", "The moon looked big enough to swallow the sky",
         "lit up the night", "looked very large"),
        ("The playground has a slide", "The playground is a sea of children", "The playground is so noisy they can hear it on Mars",
         "full of children", "very noisy"),
    ),
}
_KINDS = ("literal description", "metaphor", "hyperbole")


def _figure(rng, split, i, a, b):
    main, other = rng.sample(_FIGURES[split], 2)
    task = rng.choice(("figure", "meaning"))
    k = rng.choice((0, 1, 2)) if task == "figure" else rng.choice((1, 2))
    target = main[k]
    context = _lines(rng, a, target, b, rng.choice(other[:3]))
    if task == "figure":
        x, y, z = rng.sample(_KINDS, 3)
        options = f"{x}, {y} or {z}"
        question = (f"Which label fits {a}'s words, {options}?",
                    f"How would you describe what {a} said, {options}?",
                    f"Which kind of language did {a} use, {options}?")[i]
        answer = _KINDS[k]
    else:
        opts = _choices(rng, f'"{main[3]}"', f'"{main[4]}"')
        question = (f"Which idea does {a} mean, {opts}?", f"Which meaning fits {a}'s line, {opts}?",
                    f"What is {a} really saying, {opts}?")[i]
        answer = main[2 + k]
    return _row(split, task, context, question, answer, speaker=a, line=target,
                kind=_KINDS[k], meaning=main[k + 2] if k else None)


def generate(rng: Random, stage: int, split: str) -> dict:
    """Return one short question. All task answers have a single closed key."""
    if stage not in (1, 2, 3, 4) or split not in _SPLITS:
        raise ValueError("Expected stage 1-4 and split train, val or test")
    a, b = rng.sample(_NAMES[split], 2)
    return (_forms, _amounts, _simile, _figure)[stage - 1](rng, split, _SPLITS.index(split), a, b)
