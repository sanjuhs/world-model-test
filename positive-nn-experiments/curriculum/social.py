"""Short, auditable social stories. Public entry points are generate and contrast_set.

A world, a character's belief, and a spoken claim are separate pieces of evidence.
The scored text is derived from those facts. Metadata is for auditing only.
"""
from __future__ import annotations

# Separate people and settings even when the same concept recurs across splits.
# Betty, Sam and sugar are deliberately reserved for the handwritten assessment.
_NAMES = {
    "train": ("Mia Leo Max Ada Noah Eva Emma Ben Rose Joe Dee Tom Finn Lia Kay "
              "Zara Ravi Kai Nina Omar Hana Lin Anya Arlo Iris Eli Alma Jack Mei "
              "Sofia Jude Ruth Pia Carla Yuri").split(),
    "val": "Nell Mabel Ron Nia Ivan Gail Zack Elsa Amos Dora".split(),
    "test": "Tess Remy Lola Gus Ruby Alice Felix Paul Oscar Joy".split(),
}
_PLACES = {
    "train": ("park", "lake", "farm", "school", "garden", "market", "beach",
              "camp", "fair", "zoo", "playground", "hall", "museum", "club"),
    "val": ("courtyard", "aquarium", "picnic", "town square"),
    "test": ("station", "theater", "harbor", "village festival"),
}
_FOODS = ("apples", "pears", "figs", "grapes", "peaches", "berries", "plums",
          "oranges", "beans", "peas", "cookies", "carrots", "cherries", "lemons",
          "dates", "melons", "bananas", "cakes", "muffins", "rolls")
_ITEMS = ("ball", "marble", "ring", "badge", "card", "key", "spoon", "coin",
          "shell", "ribbon", "stone", "scarf", "note", "toy car", "watch", "flag",
          "pencil", "bell", "brush", "map", "puzzle", "sock", "gift", "book")
_COLORS = "red blue green yellow black white pink gold purple brown".split()
_HOLDERS = ("bag", "box", "bin", "basket", "case", "bucket")
_LABELS = dict(true="truth", mistaken="mistake", deception="lie", unknown="unknown")


def _cast(rng, split):
    if split not in _NAMES:
        raise ValueError("split must be train, val or test")
    return (*rng.sample(_NAMES[split], 2), rng.choice(_PLACES[split]))


def _record(split, task, form, context, question, answer, **facts):
    return dict(task=task, context=context, question=question, answer=answer,
                facts=facts, template=f"{split}_{task}_{form}")


def _likes(rng, split):
    who, friend, place = _cast(rng, split)
    liked, disliked = rng.sample(_FOODS, 2)
    form = rng.randrange(3)
    context = (
        f"At the {place}, {who} likes {liked} but dislikes {disliked}. {friend} likes {disliked}.",
        f"At the {place}, {who} dislikes {disliked}. {friend} likes {disliked}. {who} likes {liked}.",
        f"At the {place}, {friend} likes {disliked}. {who} likes {liked} and dislikes {disliked}.",
    )[form]
    question, answer = rng.choice([
        (f"What does {who} like?", liked),
        (f"What does {who} dislike?", disliked),
        (f"Who dislikes {disliked}?", who),
        (f"Who likes {disliked}?", friend),
        (f"Does {who} like {liked}?", "yes"),
        (f"Does {who} like {disliked}?", "no"),
    ])
    return _record(split, "likes", form, context, question, answer,
                   subject=who, friend=friend, liked=liked, disliked=disliked)


def _keeping(rng, split):
    who, friend, place = _cast(rng, split)
    thing, other = rng.sample(_ITEMS, 2)
    lines = [f"{who} kept the {thing}.", f"{friend} kept the {other}."]
    rng.shuffle(lines)
    form = rng.randrange(2)
    context = (f"The game ended at the {place}. " + " ".join(lines) if form == 0 else
               f"At the {place}, {friend} was keeping the {other} while {who} was keeping the {thing}.")
    owner, item = rng.choice([(who, thing), (friend, other)])
    question, answer = rng.choice([
        (f"What object did {owner} keep?", item),
        (f"Who kept the {item}?", owner),
        (f"Where were the children?", place),
    ])
    return _record(split, "keeping", form, context, question, answer,
                   owners={thing: who, other: friend}, place=place)


def _preference(rng, split):
    who, friend, place = _cast(rng, split)
    first, second = rng.sample(_FOODS, 2)
    # Preference doesn't determine whether the second food is liked.
    attitude = rng.choice(["yes", "no", "unknown"])
    details = {"yes": f"{who} likes {second} too.",
               "no": f"{who} dislikes {second}.",
               "unknown": f"{friend} likes {second} too."}
    form = rng.randrange(2)
    comparison = (f"{who} prefers {first} to {second}." if form else
                  f"{who} likes {first} more than {second}.")
    context = f"At the {place}, {friend} likes {first}. {comparison} {details[attitude]}"
    question, answer = rng.choice([
        (f"Does {who} like {second}?", attitude),
        (f"Does {who} dislike {second}?", {"yes": "no", "no": "yes", "unknown": "unknown"}[attitude]),
        (f"Which food does {who} prefer?", first),
    ])
    return _record(split, "preference", form, context, question, answer,
                   subject=who, preferred=first, second=second, likes_second=attitude)


def _access(rng, split):
    who, friend, place = _cast(rng, split)
    allowed, denied = rng.sample(_COLORS, 2)
    badge = rng.choice([allowed, denied, None])
    item = rng.choice([obj for obj in _ITEMS if obj != "badge"])
    # Each child wears one badge. Permission and the physical badge color are
    # independently queried so a negative answer cannot be a proxy for refusal.
    lines = [f"{who} wears a {badge} badge." if badge else f"{who} wears a badge under a coat.",
             f"{friend} wears a {rng.choice([allowed, denied])} badge."]
    rng.shuffle(lines)
    context = (f"At the {place}, each child wears one badge. Anyone with a {allowed} badge may "
               f"borrow the {item}. Nobody else may. " + " ".join(lines))
    ask_rule = rng.choice([True, False])
    queried = allowed if ask_rule else rng.choice([allowed, denied])
    question = (f"May {who} borrow the {item}?" if ask_rule else
                f"Is the badge worn by {who} {queried}?")
    answer = "unknown" if badge is None else ("yes" if badge == queried else "no")
    return _record(split, "permission" if ask_rule else "badge_color", "badge",
                   context, question, answer, subject=who, allowed=allowed,
                   badge=badge, queried_color=queried, item=item)


def _move(rng, stage, split):
    who, friend, place = _cast(rng, split)
    item = rng.choice(_ITEMS)
    holder = rng.choice(_HOLDERS)
    start, end = [f"{color} {holder}" for color in rng.sample(_COLORS, 2)]
    intro = f"At the {place}, {who} put the {item} in the {start}."
    change = f"{friend} moved it to the {end}."
    if stage == 2:
        question, answer = rng.choice([
            (f"Where was the {item} at first?", start),
            (f"Where is the {item} now?", end),
            (f"Who moved the {item}?", friend),
        ])
        return _record(split, "location_change", "move", f"{intro} {change}",
                       question, answer, start=start, end=end, item=item, mover=friend)
    seen = rng.choice([True, False])
    observation = (f"{who} saw the move." if seen else
                   f"{who} was away during the move. Nobody told {who}.")
    context = f"{intro} {change} {observation}"
    task, question, answer = rng.choice([
        ("belief", f"Where does {who} think the {item} is?", end if seen else start),
        ("reality", f"Where is the {item} really?", end),
        ("witness", f"Did {who} see the {item} being moved?", "yes" if seen else "no"),
    ])
    return _record(split, task, "move", context, question, answer,
                   subject=who, start=start, end=end, item=item, seen=seen)


# Each need has a matching action. Both needs are present, in random order.
_ACTIONS = (
    ("was thirsty", "drink water"), ("felt cold", "put on a coat"),
    ("wanted to read", "open a book"), ("wanted to draw", "find a pencil"),
    ("was hungry", "eat a snack"), ("wanted to rest", "sit down"),
    ("had muddy hands", "wash up"), ("wanted to see the time", "check a watch"),
    ("wanted to stay dry in the rain", "open an umbrella"),
    ("wanted to tell a friend the news", "write a letter"),
)


def _motive(rng, split):
    who, friend, place = _cast(rng, split)
    (need, action), (other, alternative) = rng.sample(_ACTIONS, 2)
    lines = [f"{who} {need}.", f"{friend} {other}."]
    rng.shuffle(lines)
    form = rng.randrange(2)
    context = f"The children were at the {place}. " + " ".join(lines)
    if form:
        context += f" {who} decided to {action}."
        question, answer = f"Why did {who} decide to {action}?", f"{who} {need}"
    else:
        options = [action, alternative]
        rng.shuffle(options)
        question = f"What would help {who} more, {options[0]} or {options[1]}?"
        answer = action
    return _record(split, "motive", form, context, question, answer,
                   subject=who, need=need, action=action, friend=friend, other_need=other)


def contrast_set(rng, split):
    """Four versions of one scene. The speaker always wants to convince the listener.

    The claim stays fixed. Only the actual location and evidence about the
    speaker's belief change. No word like 'lied' appears in any narrative.
    """
    speaker, listener, place = _cast(rng, split)
    item = rng.choice(_ITEMS)
    holder = rng.choice(_HOLDERS)
    claim, other = [f"{color} {holder}" for color in rng.sample(_COLORS, 2)]
    form = rng.randrange(3)
    question = rng.choice([
        f"How should we classify what {speaker} said?",
        "Was this the truth, a mistake, a lie, or unknown?",
        f"What kind of statement did {speaker} make?",
    ])
    line = f'"The {item} is in the {claim}," said {speaker}.'
    intent = rng.choice([
        f"{speaker} wanted {listener} to believe it was in the {claim}.",
        f"{speaker} wanted {listener} to think it was in the {claim}.",
    ])
    rows = []
    for condition, actual, belief in [
        ("true", claim, claim), ("mistaken", other, claim),
        ("deception", other, other), ("unknown", other, None),
    ]:
        intro = f"At the {place}, the {item} was in the {actual}."
        evidence = (
            (f"{speaker} believed it was in the {belief}." if belief else
             f"{speaker} had a private guess about its location."),
            (f"{speaker} trusted a note that named the {belief}." if belief else
             f"{speaker} trusted a note that named a hiding place."),
            (f"{speaker} was sure it was in the {belief}." if belief else
             f"Only {speaker} knew which hiding place came to mind."),
        )[form]
        rows.append(_record(split, "statement_kind", form,
                            f"{intro} {evidence} {intent} {line}",
                            question, _LABELS[condition], condition=condition,
                            speaker=speaker, listener=listener, item=item,
                            actual=actual, belief=belief, claim=claim,
                            intended_belief=claim, quote=line))
    return rows


def _perspective(rng, split):
    scene = rng.choice(contrast_set(rng, split))
    f = scene["facts"]
    task, question, answer = rng.choice([
        ("speaker_belief", f"Where did {f['speaker']} believe the {f['item']} was?", f["belief"] or "unknown"),
        ("speaker_goal", f"Where did {f['speaker']} want {f['listener']} to think it was?", f["intended_belief"]),
        ("statement_accuracy", "Was the claim correct?", "yes" if f["actual"] == f["claim"] else "no"),
        ("statement_accuracy", "Was the claim wrong?", "no" if f["actual"] == f["claim"] else "yes"),
        ("actual_location", f"Where was the {f['item']} really?", f["actual"]),
    ])
    return dict(scene, task=task, question=question, answer=answer,
                template=scene["template"].replace("statement_kind", task))


def generate(rng, stage, split):
    """Draw a single age-ordered record, deterministic given the supplied RNG."""
    if stage == 1:
        return rng.choice([_likes, _keeping])(rng, split)
    if stage == 2:
        choice = rng.randrange(3)
        if choice == 0:
            return _move(rng, stage, split)
        return (_preference if choice == 1 else _access)(rng, split)
    if stage == 3:
        return _motive(rng, split) if rng.randrange(2) else _move(rng, stage, split)
    if stage == 4:
        return rng.choice(contrast_set(rng, split)) if rng.randrange(2) else _perspective(rng, split)
    raise ValueError("stage must be 1, 2, 3 or 4")
