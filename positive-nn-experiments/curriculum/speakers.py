"""Speaker reference and viewpoint tracking in short fictional dialogues.

All tasks have one short expected answer, including the constrained rewrite.
The supplied RNG controls character order, turn order and the queried role.
"""
from __future__ import annotations

_NAMES = {
    "train": ("Ada Ben Leo Lily Maya Omar Hari Ivy Tess Ruth Pia Eli Ava Nora Niko "
              "Rose Iris Kim Theo Nina Ravi Jai Mia Tom Zara Kay Alex Dan Julia").split(),
    "val": "Ron Liam Alice Yan Paula Cliff John Alia Cole Greta Kit Ty Faith Rina".split(),
    "test": "Lola Hugo Fern Noel Klaus Tim Axel Zia Vera Marc Dave Gwen Uma Mona".split(),
}
_ITEMS = ("toy car", "book", "doll", "shell", "marble", "pencil", "hat", "coat",
          "scarf", "crayon", "drum", "bell", "kite", "coin", "brush", "puzzle",
          "watch", "flute", "flag", "ribbon", "mask", "cup", "bat", "ball")
_COLORS = "red blue green yellow purple black white pink brown gold".split()
_HOLDERS = ("box", "basket", "case", "bag", "bin")


def _row(split, task, form, context, question, answer, names, target, **facts):
    return {
        "task": task, "template": f"{split}_{task}_{form}",
        "context": context, "question": question, "answer": answer,
        "facts": dict(speakers=names, target_index=target, **facts),
    }


def generate(rng, stage, split):
    """Create one exact-answer record. An index refers to the order of speakers."""
    if split not in _NAMES or stage not in (1, 2, 3, 4):
        raise ValueError("expected stage 1–4 and split train, val or test")
    names = rng.sample(_NAMES[split], 2)
    a, b = names
    items = rng.sample(_ITEMS, 2)
    x, y = items
    # Independent of speaker order and which item is mentioned first.
    t = rng.randrange(2)
    who, other = names[t], names[1-t]
    target, distractor = items[t], items[1-t]
    form = rng.randrange(2)

    if stage == 1:
        context = f"{a} and {b} spoke in turn. {a} wanted the {x}. {b} wanted the {y}."
        if form:
            context = f"{a} said the {x} was a favorite. {b} said the {y} was a favorite."
            q, ans = rng.choice([(f"Which item did {who} call a favorite?", target),
                                 (f"Who called the {target} a favorite?", who)])
        else:
            q, ans = rng.choice([(f"What did {who} want?", target),
                                 (f"Who wanted the {target}?", who)])
        return _row(split, "named_speaker", form, context, q, ans, names, t, items=items)

    if stage == 2:
        # Alternate mention order without changing ownership.
        quote = (f"I have my {x} and you have your {y}." if form else
                 f"You have your {y} and I have my {x}.")
        context = f'{a} said to {b}, "{quote}"'
        word = rng.choice(("I", "my") if t == 0 else ("you" if form else "You", "your"))
        if rng.randrange(2):
            q = f'Who does the word "{word}" refer to here?'
            return _row(split, "pronoun_referent", form, context, q, who, names, t,
                        pronoun=word, items=items)
        q, ans = rng.choice([(f"Who owns the {target}?", who),
                             (f"Which item belongs to {who}?", target)])
        return _row(split, "quoted_ownership", form, context, q, ans, names, t, items=items)

    if stage == 3:
        if form:
            context = f'{a} said to {b}, "I want the {x}." {b} replied, "I want the {y}."'
            question = (f'As {who} speaking to {other}, fill in both blanks. '
                        '"I want the ___ and you want the ___." What is the full sentence?')
            return _row(split, "viewpoint_rewrite", form, context, question,
                        f"I want the {target} and you want the {distractor}", names, t, items=items)
        # Each child brings the other's property. "Your" changes referent.
        context = f'{a} told {b}, "I brought your {y}." {b} replied, "I brought your {x}."'
        role = rng.choice(["owner", "carrier"])
        if role == "owner":
            q, ans = rng.choice([(f"Whose {target} was it?", who),
                                 (f"Which item belonged to {who}?", target)])
        else:
            q, ans = rng.choice([(f"Who brought the {distractor}?", who),
                                 (f"What did {who} bring?", distractor)])
        return _row(split, "turn_roles", role, context, q, ans, names, t, items=items,
                    owners={x: a, y: b}, carriers={x: b, y: a}, role=role)

    if form:
        # Either speaker can change their mind. The queried speaker need not
        # be the one who changed, and the question can ask about either time.
        changed = rng.randrange(2)
        third = rng.choice([item for item in _ITEMS if item not in items])
        context = (f'{a} told {b}, "I want the {x}." {b} replied, "I want the {y}." '
                   f'{names[changed]} then said, "I changed my mind. I want the {third} instead."')
        now = items.copy()
        now[changed] = third
        first = bool(rng.randrange(2))
        q = f"What did {who} want at first?" if first else f"What does {who} want now?"
        return _row(split, "revised_want", form, context, q, (items if first else now)[t],
                    names, t, initial=items, latest=now, changed_index=changed,
                    when="first" if first else "now")

    # Exactly one speaker misses the update. Ask before that child returns.
    left = rng.randrange(2)
    c, d = rng.sample(_COLORS, 2)
    holder = rng.choice(_HOLDERS)
    context = (f'{a} told {b}, "I put the {x} in the {c} {holder}." {b} said, "I saw you." '
               f'{names[left]} left. {names[1-left]} secretly moved the {x} to the {d} {holder}. '
               f'Nobody told {names[left]}.')
    q, ans, task = rng.choice([
        (f"What color {holder} does {who} think holds the {x}?", c if t == left else d,
         "dialogue_belief"),
        (f"Does {who} know about the move?", "no" if t == left else "yes",
         "dialogue_access"),
    ])
    return _row(split, task, form, context, q, ans, names, t, item=x,
                first_color=c, final_color=d, left_index=left, holder=holder)
