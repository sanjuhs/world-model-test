"""Small, reproducible English lessons. All randomness comes from the caller.

Names, settings and prompt frames are held out by split. Concepts and story
mechanics recur deliberately so that transfer can be tested on new bindings.
For open writing tasks the answer is one possible reference, not an exact key.
"""

_NAMES = {
    "train": "Ada Amir Anya Arlo Ava Ben Cleo Dani Dev Eli Eva Finn Gia Hana Hugo Iris Ivy Jay Jia Kai Kim Leo Lia Luca Mia Mina Nico Noor Owen Pia Ravi Remi Rio Rosa Tia Uma Zoya".split(),
    "val": "Abel Alba Alia Beau Cora Dipa Erin Farah Ivan Jaya Kira Liam Lulu Nia Vera Rina Nell Elsa".split(),
    "test": "Alice Aria Bina Bruno Gus Tess Felix Hope Jane Lina Meera Milo Nora Oona Paul Petra Ryan Ruby".split(),
}

# Places where children could plausibly meet and play outdoors.
_PLACES = {
    "train": ("park", "playground", "farm", "campsite", "orchard", "village green",
              "schoolyard", "picnic ground", "village square", "fair", "ranch", "market",
              "community garden", "summer camp", "cottage", "festival"),
    "val": ("botanical garden", "county fair", "day camp", "park entrance",
            "sports field", "village market", "farmhouse", "picnic area"),
    "test": ("campground", "flower show", "village fair", "town park",
             "play area", "garden party", "outdoor market", "school picnic"),
}

_SPLITS = ("train", "val", "test")


def _record(split, task, family, context, question, answer, **facts):
    return dict(task=task, template=f"{split}_{family}", context=context,
                question=question, answer=answer, facts=facts)


def _article(noun):
    return ("an " if noun[0] in "aeiou" and noun != "ukulele" else "a ") + noun


def _choice(rng, a, b):
    x, y = rng.sample((a, b), 2)
    return f"{x} or {y}"


_NOUNS = {
    "fruit": ("apple", "orange", "banana", "pear", "peach", "plum", "mango", "lemon"),
    "toy": ("teddy bear", "doll", "toy truck", "yo-yo", "toy train", "puppet", "toy robot"),
    "musical instrument": ("flute", "violin", "guitar", "drum", "trumpet", "ukulele", "tambourine"),
    "tool": ("hammer", "screwdriver", "wrench", "paintbrush", "rake", "spade", "trowel"),
    "flower": ("daisy", "rose", "tulip", "lily", "sunflower", "daffodil", "poppy"),
    "vegetable": ("carrot", "potato", "onion", "turnip", "radish", "cabbage", "beet"),
    "piece of clothing": ("jacket", "coat", "shirt", "sweater", "scarf", "hat", "dress"),
}

_BINDING = (
    ("{name}'s {item} is at the {place}.", "{name} left their {item} at the {place}.",
     "At the {place}, {name} has {_item} of their own."),
    ("The {item} at the {place} belongs to {name}.", "{name} keeps their {item} at the {place}."),
    ("At the {place} is {_item} owned by {name}.", "{name} brought their {item} to the {place}."),
)
_ASK = {
    "object_identification": ("What does {name} own?", "Which item belongs to {name}?", "Name the thing that is {name}'s."),
    "noun_category": ("Is the {item} {options}?", "Which label fits the {item}, {options}?", "Would you call the {item} {options}?"),
    "place_binding": ("Where is the {item}?", "At which place can you find the {item}?", "Name the location of the {item}."),
    "owner_binding": ("Who owns the {item}?", "Whose {item} is it?", "Who does the {item} belong to?"),
}


def _binding(rng, split, i, a, b, place):
    other = rng.choice([x for x in _PLACES[split] if x != place])
    cats = rng.sample(tuple(_NOUNS), 2)
    rows = []
    lines = []
    for name, loc, category in zip((a, b), (place, other), cats):
        item = rng.choice(_NOUNS[category])
        row = dict(name=name, place=loc, item=item, category=category)
        rows.append(row)
        lines.append(rng.choice(_BINDING[i]).format(**row, _item=_article(item)))
    target = rng.randrange(2)
    row = rows[target]
    task = rng.choice(tuple(_ASK))
    field = {"object_identification": "item", "noun_category": "category",
             "place_binding": "place", "owner_binding": "name"}[task]
    options = _choice(rng, *map(_article, cats))
    question = _ASK[task][i].format(**row, options=options)
    return _record(split, task, task, " ".join(lines), question, row[field],
                   bindings=rows, target=target, field=field)


# Two distinct cues per sense. Evaluation uses a different cue from training.
_SENSES = (
    ("apple", ("fruit", "A cut an apple into slices.", "A bit into a crisp apple."),
     ("company", "A saw that Apple had released a phone.", "A read that Apple makes computers.")),
    ("bat", ("animal", "A saw a bat fly out of a cave.", "A watched a bat hang upside down."),
     ("sports equipment", "A hit a ball with a bat.", "A held the bat by its wooden handle.")),
    ("bank", ("river edge", "A sat on the bank and watched the river.", "A pulled a boat onto the muddy bank."),
     ("financial institution", "A put money in the bank.", "A opened a savings account at the bank.")),
    ("bark", ("tree covering", "A felt the rough bark of an oak.", "A saw bark peeling off a tree."),
     ("dog sound", "A heard a puppy bark.", "A knew the dog by its loud bark.")),
    ("mouse", ("animal", "A saw a mouse nibble cheese.", "A watched a mouse scurry into a hole."),
     ("computer device", "A clicked the mouse to open a file.", "A moved the mouse to point at an icon.")),
    ("crane", ("bird", "A watched a crane stretch its wings.", "A saw a crane catch a fish in its beak."),
     ("machine", "A saw a crane lift a steel beam.", "A watched a crane lower a heavy load on a cable.")),
    ("ring", ("jewelry", "A wore a ring on one finger.", "A tried on a silver ring."),
     ("sound", "A heard the phone ring.", "A woke up to the ring of a bell.")),
    ("spring", ("season", "A planted seeds in spring after winter ended.", "A saw the first flowers of spring."),
     ("coil", "A found a metal spring inside a pen.", "A squeezed a spring and it bounced back.")),
    ("jam", ("fruit spread", "A put jam on toast.", "A made jam from berries."),
     ("traffic delay", "A was stuck in a traffic jam.", "A saw a jam of cars blocking the road.")),
    ("seal", ("animal", "A watched a seal dive for fish.", "A saw a seal clap its flippers."),
     ("closure", "A broke the seal on a jar.", "A checked the seal around a lid for leaks.")),
)


def _sense(rng, split, i, a, b, place):
    word, x, y = rng.choice(_SENSES)
    sense = rng.choice((x, y))
    clue = sense[1 if i == 0 else 2].replace("A ", a + " ", 1)
    intro = ("At the {place}, {a} told {b} about yesterday.",
             "{b} heard this story from {a} at the {place}.",
             "{a} shared a memory with {b} at the {place}.")[i]
    opts = _choice(rng, x[0], y[0])
    question = ('Does "{word}" mean {opts}?', 'Which meaning fits "{word}" here, {opts}?',
                'In this story, what does "{word}" refer to, {opts}?')[i]
    return _record(split, "word_sense", "word_sense", intro.format(a=a, b=b, place=place) + " " + clue,
                   question.format(word=word, opts=opts), sense[0], word=word, sense=sense[0], cue=clue)


# Portable objects, a reason to borrow one, and a concrete result.
_LOANS = (
    ("pencil", "draw a map", "marked the path home"),
    ("brush", "paint a sign", "painted the letters blue"),
    ("magnifying glass", "study a leaf", "spotted tiny veins"),
    ("camera", "take a picture", "caught a butterfly on film"),
    ("ruler", "measure a twig", "found it was ten centimeters long"),
    ("notebook", "write a poem", "filled a page with rhymes"),
    ("cup", "get a drink", "filled it with cold water"),
    ("basket", "gather fallen leaves", "collected red and gold leaves"),
    ("flute", "play a tune", "played a cheerful song"),
    ("pair of binoculars", "watch the birds", "saw a robin feeding its young"),
    ("ball", "practice catching", "caught five throws in a row"),
    ("book", "read a story", "read about a dragon"),
)


def _reading(rng, split, i, a, b, place):
    obj, goal, result = rng.choice(_LOANS)
    what = _article(obj)
    pair = _pair(rng, a, b)
    scene = (
        f"{pair} met at the {place}. {a} wanted to {goal}. {b} lent {a} {what}.",
        f"At the {place}, {a} hoped to {goal}. Luckily, {b} had {what} for {a} to borrow.",
        f"{a} went to the {place} to {goal}. There, {a} borrowed {what} from {b}.",
    )[i]
    ctx = f"{scene} {a} {result}."
    facts = dict(borrower=a, lender=b, item=obj, place=place, goal=goal, result=result)
    if rng.random() < 0.35:
        q = ("Retell the story in two sentences.", "Give a short account of what happened.",
             "Sum up the favor and its result.")[i]
        ans = f"{b} lent {a} {what} at the {place}. {a} {result}."
        return _record(split, "retelling", "loan_retell", ctx, q, ans, **facts)
    field, questions = rng.choice((
        ("lender", (f"Who lent the {obj}?", f"Who helped {a}?", f"Who did {a} borrow from?")),
        ("borrower", (f"Who borrowed the {obj}?", f"Who needed the {obj}?", f"Who got help from {b}?")),
        ("item", (f"What did {a} borrow?", f"What did {b} lend?", f"Which object did {a} use?")),
        ("goal", (f"What did {a} want to do?", f"What was {a} hoping to do?", f"What did {a} go there to do?")),
    ))
    return _record(split, "reading_qa", "loan_" + field, ctx, questions[i], facts[field], field=field, **facts)


# Each problem has two outcomes with contrasting emotional cues.
_EVENTS = (
    ("lost a lucky coin", ("found it under a bench", "relieved", "smiled and tucked the coin away"),
     ("searched until dark without finding it", "sad", "walked home with empty pockets")),
    ("entered a drawing contest", ("won first prize", "proud", "showed everyone the bright ribbon"),
     ("learned that the drawing had not won", "disappointed", "sighed and put the drawing away")),
    ("planted a little seed", ("saw a green shoot a week later", "happy", "ran to share the news"),
     ("found the first shoot crushed under a boot print", "sad", "gently lifted the broken stem")),
    ("made a paper boat", ("watched it float across a tub", "proud", "gave the boat a name"),
     ("saw it sink at once", "disappointed", "took the soggy paper out")),
    ("waited for a puppy that had run off", ("heard a familiar bark and saw the puppy return", "relieved", "gave the puppy a hug"),
     ("still had no sign of the puppy at dusk", "worried", "asked for help with the search")),
    ("packed a sandwich for lunch", ("found a surprise cookie beside it", "happy", "saved the treat for dessert"),
     ("found ants all over it", "upset", "asked for another lunch")),
    ("practiced a song for a show", ("heard the crowd cheer after the song", "proud", "took a bow"),
     ("forgot the words on stage", "embarrassed", "blushed and asked to start over")),
    ("spent an hour building a tower", ("finished the tallest tower in the group", "proud", "posed for a photo beside it"),
     ("saw the tower tumble before it was done", "disappointed", "sat down among the fallen blocks")),
)


def _events(rng, split, i, a, b, place):
    start, left, right = rng.choice(_EVENTS)
    event, emotion, ending = rng.choice((left, right))
    pair = _pair(rng, a, b)
    lead = (f"{pair} were at the {place}.", f"{b} joined {a} at the {place}.",
            f"One day, {pair} visited the {place}.")[i]
    ctx = f"{lead} {a} {start}. {a} {event}."
    task = rng.choice(("cause", "emotion", "story_completion"))
    if task == "cause":
        ctx += f" {a} felt {emotion}."
        q = (f"Why did {a} feel {emotion}?", f"What made {a} feel {emotion}?",
             f"What happened to make {a} feel {emotion}?")[i]
        ans = f"{a} {event}"
    elif task == "emotion":
        opts = _choice(rng, left[1], right[1])
        q = (f"Did {a} probably feel {opts}?", f"Which feeling suits {a} better, {opts}?",
             f"How did {a} most likely feel, {opts}?")[i]
        ans = emotion
    else:
        q = ("Finish with one likely action.", "Add one sentence showing what happened next.",
             "Give the story a fitting final sentence.")[i]
        ans = f"{a} {ending}."
    return _record(split, task, "event_" + task, ctx, q, ans, actor=a, setup=start,
                   event=event, feeling=emotion, ending=ending)


# The actions are past tense so that either role can also narrate as "I".
# Each alternate resolves the same problem by a different route.
_PLOTS = (
    ("kite", "found a kite caught in a tree", "fetched a long pole", "nudged the kite free",
     "waited for the wind to turn. A gust lifted the kite free"),
    ("puppy", "found a lost puppy", "read the number on its tag", "called the owner",
     "asked around. A child recognized the puppy and ran to hug it"),
    ("drum", "needed a drum for a parade", "found an empty tin", "played a beat on the lid",
     "borrowed a drum from the band and joined the parade"),
    ("card", "wanted to make a card but had no paper", "offered an old envelope", "drew a heart on the back",
     "found a wide leaf and wrote a greeting on it"),
    ("boat", "made a toy boat that leaked", "found some wax", "sealed the leak just in time",
     "cut a patch from a sticker. The little boat floated again"),
    ("hat", "lost a hat in the wind", "spotted it under a cart", "put it back on",
     "held out a net. The flying hat landed right inside"),
    ("tent", "had a tent with a missing peg", "found a sturdy stick", "used it to hold the tent down",
     "tied the loose rope to a tree. The tent stood firm"),
    ("lantern", "found a lantern that would not light", "brought fresh batteries", "lit the path home",
     "borrowed a flashlight and led the way home"),
    ("picnic", "planned a picnic but forgot the blanket", "found a big table", "set out the food",
     "spread out two coats. There was room for everyone"),
    ("flag", "needed a flag for a race", "offered a red scarf", "waved it to start the race",
     "made a flag from a paper bag and gave the starting signal"),
    ("map", "found a torn map", "lined up the pieces", "followed the trail to a hidden box",
     "asked a guide for a new map. The trail led to a secret garden"),
    ("box", "found a locked box", "discovered a key in the grass", "opened the lid and found a poem",
     "took it to the lost and found. Its owner came back for it"),
)


def _writing(rng, split, i, a, b, place):
    obj, problem, help_, result, alternate = rng.choice(_PLOTS)
    task = rng.choice(("creative_story", "alternate_ending", "perspective"))

    def tell(p, h):
        return f"At the {place}, {p} {problem}. {h} {help_}. {p} {result}."

    story = tell(a, b)
    facts = dict(hero=a, helper=b, place=place, object=obj, problem=problem, help=help_, result=result)
    if task == "creative_story":
        people = _pair(rng, a, b)
        ctx = (f"Characters: {people}. Setting: the {place}. Include a {obj}.",
               f"Imagine {people} at the {place}. A {obj} matters to the story.",
               f"Use these ingredients: {people}, the {place}, and a {obj}.")[i]
        q = ("Write three sentences about a problem and how the friends solve it.",
             "Tell a short story in which one friend helps the other.",
             "Write a tiny adventure with a problem, a helpful act and an ending.")[i]
        ans = story
    elif task == "alternate_ending":
        ctx = story
        q = ("Replace the last two sentences with a different solution.",
             "Keep the first sentence and invent a new ending.",
             "How else could the problem end? Give only the new ending.")[i]
        ans = f"{a} {alternate}."
        facts["alternate"] = alternate
    else:
        ctx = story
        speaker = rng.choice((a, b))
        q = (f'Retell this as {speaker}, using "I".', f"Tell the same story in {speaker}'s voice.",
             f"Imagine you are {speaker}. What happened to you and your friend?")[i]
        ans = tell("I" if speaker == a else a, "I" if speaker == b else b)
        facts["speaker"] = speaker
    return _record(split, task, "writing_" + task, ctx, q, ans, **facts)


def _pair(rng, a, b):
    return " and ".join(rng.sample((a, b), 2))


def generate(rng, stage, split):
    """Return a single JSON-safe lesson for a caller-seeded random.Random."""
    if split not in _SPLITS:
        raise ValueError("split must be train, val or test")
    if stage not in (1, 2, 3, 4):
        raise ValueError("stage must be 1, 2, 3 or 4")
    a, b = rng.sample(_NAMES[split], 2)
    place = rng.choice(_PLACES[split])
    if stage == 1:
        lesson = _binding
    elif stage == 2:
        lesson = _sense if rng.random() < 0.4 else _reading
    elif stage == 3:
        lesson = _events
    else:
        lesson = _writing
    return lesson(rng, split, _SPLITS.index(split), a, b, place)
