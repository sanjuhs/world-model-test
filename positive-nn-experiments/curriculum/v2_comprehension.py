"""Matched reading questions for v2. All stories and answers are made here.

Each pair exchanges just the two cues. The question, word counts and candidate
answer order stay fixed. A row of the fact table tracks a single item or person
through a chain of events. Each event can describe the rows in a different order.
Validation uses held-out pairs of ordinary words and held-out sentence frames.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import random
import re

from tokenizers import Tokenizer
from .loader import DATA, EOS

OUT = DATA.parents[1] / "corpus_v2" / "sources"
SEED = 60741
BUDGETS = {"train": (1_025_000,)*4, "val": (10_000,)*4}
TASKS = {
    1: ("at_play", "put_away", "day_trip", "little_jobs"),
    2: ("lost_and_found", "presents", "art_show", "hiding_game"),
    3: ("carry", "pass", "job_site", "pack"),
    4: ("relay", "trade", "move_again", "errands"),
}
VOCAB = {
    "name": ("Mia Leo Max Ada Noah Eva Emma Ben Joe Tom Finn Lia Kay Zara Ravi Kai Nina Omar "
             "Hana Anya Arlo Eli Jack Mei Sofia Jude Ruth Pia Yuri Nell Mabel Ron Nia Ivan "
             "Gail Zack Elsa Dora Tess Remy Lola Gus Alice Paul Oscar Joy Lily Maya Nate Theo "
             "Jai Alex Dan Julia Liam John Tim Ava Eliott Nico Jade Luis Gwen Nora Rosa").split(),
    "item": ("badge ball bead bell block book brush button card clip coin comb crayon cube "
             "doll feather flag flute flower fork glove key leaf letter marble mask medal "
             "mitten note pebble pen pencil picture pin ribbon ring scarf shell sock spoon "
             "stamp toy sticker stone ticket whistle").split(),
    "place": ("park pond barn garden shop lake beach school farm bridge gate hill camp well "
              "market tower dock library museum station hall river playground pool zoo woods "
              "tent fountain fair windmill village orchard").split(),
    "container": ("bag box basket drawer bin chest bucket cupboard trunk suitcase backpack "
                  "crate").split(),
    "color": "red blue pink brown white green black yellow purple orange silver gold".split(),
    "job": ("paint a fence", "water the plants", "feed a rabbit", "fix a bike",
            "bake a cake", "sweep the floor", "wash a dog", "tell a story",
            "sing a song", "read a poem", "teach a dance", "make a kite",
            "play a tune", "write a play", "sort the mail", "build a boat",
            "plant a tree", "make a drum", "mend a coat", "draw a map"),
}
CHORES = ("draw a bird", "copy a pattern", "count to ten", "sing a song",
          "write a poem", "read a story", "pick a team", "play a tune",
          "solve a puzzle", "fly a paper plane", "practice a dance", "eat a snack")
VOCAB["chore"] = CHORES
KINDS = dict(a="name", b="name", x="item", l="place", o="place",
             c="container", k="color", j="job", d="chore")
BEGIN = (
    "School was over for the day.", "It was a bright morning.", "What a busy day!",
    "A cold wind blew all morning.", "The weekend was here.", "It was a day to remember.",
    "The little town was full of visitors.", "The rain had finally stopped.",
    "The sun came up over the trees.", "It was the last day of summer.",
    "There was no school that day.", "The children had time to spare before lunch.",
    "There was music in the air.", "The first day of the holidays had arrived.",
    "The town was full of color.", "The air smelled of fresh bread.",
)
PAUSES = (
    "There was no time to lose.", "A gentle breeze blew.", "Time went by.",
    "Someone called out from across the road.", "A few minutes went by.",
    "A little dog ran past.", "Everyone stopped for a drink of water.",
    "A black cat watched from a window.", "A sparrow flew past.",
    "The clock chimed.", "Just then a car went by.", "A baby laughed nearby.",
    "Somebody called out the time.", "A tiny mouse ran out of sight.",
)
END = (
    "What a day!", "The children were pleased.", "It was almost time to go home.",
    "Then it was time for a rest.", "That was enough for one day.",
    "Everyone was ready for a snack.", "The children smiled at each other.",
    "A little dog wagged its tail.", "The sun came out from behind a cloud.",
    "Soon the birds began to sing.", "Everything was quiet for a moment.",
)


def key(text):
    return sha256(text.encode()).hexdigest()[:24]


def buckets():
    pools = {}
    for kind, words in VOCAB.items():
        words = list(words)
        random.Random(f"{SEED}/{kind}").shuffle(words)
        pools[kind] = [words[i::4] for i in range(4)]
    return pools


POOLS = buckets()


def draw(rng, split, kind, n):
    # Training chooses distinct buckets. Validation samples just one bucket.
    # Individual words recur in training. No within-kind pair recurs in both.
    if split == "val":
        return rng.sample(rng.choice(POOLS[kind]), n)
    return [rng.choice(pool) for pool in rng.sample(POOLS[kind], n)]


class Story:
    def __init__(self, rng, split):
        self.r, self.split, self.lines, self.questions = rng, split, [], []

    def pick(self, train, val):
        return self.r.choice((val if self.split == "val" else train).split("|"))

    def line(self, options):
        self.lines.append(self.r.choice(options.split("|")))

    def event(self, train, val, count=2, reverse=False):
        """Substitute indices into placeholders now. Fill words after the exchange."""
        clauses = []
        for i in self.r.sample(range(count), count):
            pattern = self.pick(train, val)
            def index(match):
                col = match.group(1)
                return "{" + col + str(1-i if reverse and col == "a" else i) + "}"
            clauses.append(re.sub(r"\{([a-z])\}", index, pattern))
        if count == 2 and self.r.choice([True, False]):
            last = re.sub(r"^(The|At|Inside|In|It) ", lambda m: m[0].lower(), clauses[1])
            clauses = [clauses[0] + self.r.choice([", and ", ", while "]) + last]
        self.lines.append(". ".join(clauses) + ".")

    def ask(self, direction, train, val):
        self.questions.append((direction, self.pick(train, val)))

    def pause(self):
        if self.r.random() < .6:
            self.lines.append(self.r.choice(PAUSES))


def plan(s, task):
    """A question's first key is its cue. Its second key supplies the answer."""
    if s.r.random() < .45:
        s.lines.append(s.r.choice(BEGIN))
    if task == "at_play":
        past, base = s.r.choice([("held", "hold"), ("chose", "choose"), ("found", "find"),
            ("drew", "draw"), ("took", "take"), ("carried", "carry"),
            ("picked up", "pick up"), ("pointed to", "point to"), ("showed", "show")])
        s.line("Two friends played a game.|There were two things on a mat.|The game began.")
        s.event("{a} "+past+" the {x}", "The {x} was the one {a} "+past)
        s.ask("xa", "Who "+past+" the {x}?", "Which friend "+past+" the {x}?")
        s.ask("ax", "What did {a} "+base+"?", "Which thing did {a} "+base+"?")
    elif task == "put_away":
        s.line("The room was tidy.|The little things were put away.|Look inside the room.")
        s.event("The {x} was in the {c}|The {c} held the {x}",
                "Inside the {c} was the {x}")
        s.ask("xc", "Where was the {x}?|What held the {x}?", "Where could you find the {x}?")
        s.ask("cx", "What was in the {c}?|What did the {c} hold?", "What was inside the {c}?")
    elif task == "day_trip":
        s.line("Two children went out.|It was time for a walk.|The friends took different paths.")
        s.event("{a} went to the {l}|{a} walked to the {l}|{a} ran to the {l}",
                "{a} made it to the {l}|{a} took a path to the {l}")
        s.ask("la", "Who went to the {l}?", "Which child went to the {l}?")
        s.ask("al", "Where did {a} go?", "Which place did {a} visit?")
    elif task == "little_jobs":
        s.line("The children made plans.|Two friends chose jobs.|Each child had an idea.")
        s.event("{a} wanted to {j}|{a} was eager to {j}", "{a} hoped to {j}")
        s.ask("ja", "Which child wanted to {j}?|Who wanted to {j}?", "Who hoped to {j}?")
    elif task == "lost_and_found":
        s.line("Three friends were looking for lost things.|Three children had good luck that day.")
        s.event("{a} found the {x} at the {l}|At the {l}, {a} found the {x}",
                "The {x} turned up at the {l}, where {a} found it", 3)
        s.ask("xa", "Who found the {x}?", "Who spotted the missing {x}?")
        s.ask("ax", "What did {a} find?", "Which lost thing did {a} find?")
        s.ask("xl", "Where was the {x} found?", "Where did the {x} turn up?")
        s.ask("lx", "What was found at the {l}?", "Which object turned up at the {l}?")
    elif task == "presents":
        s.line("It was time to give out gifts.|The children had picked out presents.")
        s.event("{a} gave the {x} to {b}|{a} handed {b} the {x}|{b} got the {x} from {a}",
                "The {x} went from {a} to {b}")
        s.ask("xb", "Who got the {x}?|Who was given the {x}?", "Who received the {x}?")
        s.ask("bx", "What did {b} get?", "What did {b} receive?")
        s.ask("xa", "Who gave away the {x}?", "Who gave the {x} as a gift?")
        s.ask("ba", "Who gave {b} something?", "Who did {b} get a gift from?")
    elif task == "art_show":
        s.line("Three children drew pictures for a show.|The art club had three new drawings.")
        s.event("{a} drew a {k} {x}|{a} made a picture of a {k} {x}",
                "The drawing of a {k} {x} was by {a}", 3)
        s.ask("kx", "What was {k} in the show?", "What object was drawn in {k}?")
        s.ask("xa", "Who drew the {x}?", "Whose drawing showed the {x}?")
        s.ask("xk", "What color was the {x}?", "What was the color of the {x}?")
        s.ask("ak", "What color did {a} use?", "Which color did {a} choose?")
    elif task == "hiding_game":
        s.line("Three children hid one thing each.|The game was to hide things around the room.")
        s.event("{a} hid the {x} in the {c}|{a} put the {x} inside the {c}",
                "In the {c}, {a} hid the {x}", 3)
        s.ask("ax", "What did {a} hide?", "Which thing did {a} hide?")
        s.ask("xc", "Where was the {x} hidden?", "Where would you look for the {x}?")
        s.ask("ca", "Who hid something in the {c}?", "Who used the {c} as a hiding place?")
    elif task in ("carry", "pass", "relay", "trade"):
        s.line("Two children each had a small part in a game.|The children were getting ready for a race.|The class was helping with a fair.")
        s.event("{a} picked up the {x}|{a} took the {x}|{a} held the {x}",
                "The {x} was in the hands of {a}")
        s.pause()
        if task in ("pass", "relay"):
            s.event("{a} handed the item to {b}|{b} took the object from {a}",
                    "The item that {a} held went to {b}")
        if task == "pass":
            s.ask("xb", "Who received the {x}?|Who got the {x} in the end?",
                  "Which person has the {x} now?")
            s.ask("bx", "What did {b} receive?|What does {b} have now?",
                  "Which object ended up with {b}?")
        else:
            if task == "relay":
                s.line("The new pair set off right away.|Each new runner took the item along.")
                s.event("{b} took the item to the {l}|{b} brought the object to the {l}",
                        "The object with {b} arrived at the {l}")
            else:
                swap = task == "trade" and s.r.choice([True, False])
                if swap:
                    s.line("The children traded items.|Then the two children swapped what they held.")
                elif task == "trade":
                    s.line("The children decided not to trade.|Each child kept the original item.")
                s.event("{a} carried the item to the {l}|{a} left the object at the {l}",
                        "The item in the hands of {a} went to the {l}", reverse=swap)
            s.ask("xl", "Where did the {x} end up?|Where was the {x} taken?",
                  "Which place did the {x} reach?")
            s.ask("lx", "What was taken to the {l}?|What ended up at the {l}?",
                  "Which object reached the {l}?")
    elif task in ("job_site", "errands"):
        s.line("The club had plans for the afternoon.|The teacher gave out special jobs.")
        s.event("{a} had to {d}|{a} was asked to {d}", "It was up to {a} to {d}")
        s.pause()
        if task == "errands":
            s.line("Two helpers took over the jobs.")
            s.event("{b} took over for {a}|{a} gave the job to {b}", "{b} replaced {a}")
            s.event("{b} did the job at the {l}|{b} went to the {l} to do the job",
                    "At the {l}, {b} finished the task")
        else:
            s.event("{a} did the job at the {l}|{a} went to the {l} to do the job",
                    "At the {l}, {a} finished the task")
        s.ask("dl", "Where did someone {d}?", "Where was it someone's job to {d}?")
        s.ask("ld", "What was the job at the {l}?", "What was someone asked to do at the {l}?")
    elif task in ("pack", "move_again"):
        s.line("Two boxes went on a trip.|A driver had two boxes to deliver.|The class sent two boxes away.")
        s.event("The {k} box held the {x}|The {x} was in the {k} box",
                "Inside the {k} box was the {x}")
        s.pause()
        if task == "move_again":
            s.event("The {k} box went to the {o}|The {k} box was left at the {o}",
                    "The first stop for the {k} box was the {o}")
            s.line("Later, both boxes were moved again.|The next day both boxes went on to new places.")
        s.event("The {k} box arrived at the {l}|The {k} box was taken to the {l}",
                "At last the {k} box reached the {l}")
        s.line("Both boxes stayed shut.|Nobody took anything out.|No one opened either box.")
        s.ask("xl", "Where did the {x} end up?", "Where was the {x} at the end?")
        s.ask("lx", "What object ended up at the {l} inside a box?",
                  "What was in the box that ended up at the {l}?")
        if task == "move_again":
            s.ask("xo", "Where did the {x} go first?", "What was the first stop for the {x}?")
            s.ask("ox", "What item first went to the {o} in a box?",
                  "Which thing made its first stop at the {o}?")
    else:
        raise ValueError(task)
    if s.r.random() < .55:
        s.lines.append(s.r.choice(END))


def bag(text):
    return tuple(sorted(re.findall("[a-z]+", text.lower())))


def family(r, split, stage, lesson):
    task = r.choice(TASKS[lesson])
    s = Story(r, split)
    plan(s, task)
    body = " ".join(s.lines)
    (cue, answer), question = r.choice(s.questions)
    slots = sorted(set(re.findall(r"\{([a-z][0-2])\}", body)))
    values = {}
    for kind in sorted({KINDS[f[0]] for f in slots}):
        fields = [f for f in slots if KINDS[f[0]] == kind]
        values.update(zip(fields, draw(r, split, kind, len(fields))))
    target = r.randrange(2)
    query = values[cue + str(target)]
    q = question.format(**{cue: query})
    rows = []
    for flip in r.sample([0, 1], 2):
        w = dict(values)
        if flip:
            first, second = cue+"0", cue+"1"
            w[first], w[second] = w[second], w[first]
        context = body.format(**w)
        context = re.sub(r"\ba orange\b", "an orange", context)
        prompt = f"{context}\nQ: {q}\nA:"
        word = w[answer + str(target ^ flip)]
        short = (word if answer in "ab" else "To "+word if answer == "d"
                 else word.capitalize() if answer == "k" else "The "+word)
        suffix = " "+short+"."
        rows.append(dict(id="cmp-"+key(prompt), source="comprehension", stage=stage,
            lesson=lesson, task=task, prompt=prompt, answer=suffix, text=prompt+suffix,
            facts=dict(values=w, cue=cue, query=query, answer_field=answer)))
    fid = "cmp-"+key("|".join(sorted(row["id"] for row in rows)))
    for row in rows:
        row["family"] = fid
    return rows


def check(row, tok):
    prompt, answer = row["prompt"], row["answer"]
    text = row["text"]
    assert text == prompt + answer and prompt.endswith("\nA:") and answer.startswith(" ")
    assert row["id"] == "cmp-" + key(prompt) and row["task"] in TASKS[row["lesson"]]
    assert 1 <= row["lesson"] <= row["stage"] <= 4
    assert not re.search(r"\b(betty|sam|sugar)\b|[{}]|  ", text.lower())
    f = row["facts"]
    idx, = [i for i in "01" if f["values"][f["cue"]+i] == f["query"]]
    assert f["query"] in prompt.split("\nQ: ")[1]
    expected = f["values"][f["answer_field"]+idx]
    assert answer.lower().endswith(" "+expected.lower()+".")
    ids = tok.encode(text).ids
    assert tok.decode(ids) == text and min(ids) > 3
    assert tok.encode(prompt).ids + tok.encode(answer).ids == ids
    return len(ids)+1


def generate(tok):
    OUT.mkdir(exist_ok=True, parents=True)
    seen = set()
    for split in ("val", "train"):
        path = OUT/f"comprehension.{split}.jsonl"
        with path.with_suffix(".tmp").open("w", encoding="utf-8") as dest:
            for stage, budget in enumerate(BUDGETS[split], 1):
                r = random.Random(f"{SEED}/{stage}/{split}")
                count = replay = skips = 0
                while count < budget:
                    level = (r.randrange(1, stage) if stage > 1 and replay < count*.18
                             else stage)
                    pair = family(r, split, stage, level)
                    keys = {row["id"] for row in pair}
                    if keys & seen:
                        continue
                    assert len(keys) == 2 and bag(pair[0]["prompt"]) == bag(pair[1]["prompt"])
                    sizes = [len(tok.encode(row["text"]).ids)+1 for row in pair]
                    if max(sizes) > 128:
                        skips += 1
                        continue
                    for row in pair:
                        dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")
                    seen.update(keys)
                    count += sum(sizes)
                    replay += sum(sizes) if level < stage else 0
                print(split, stage, count, "revision", replay, "long pairs skipped", skips, flush=True)
        path.with_suffix(".tmp").replace(path)


def audit(tok):
    ids, families, validation_pairs, contexts = set(), set(), set(), set()
    words = defaultdict(set)
    for split in ("val", "train"):
        counts, tasks, revision = Counter(), Counter(), Counter()
        answers = Counter()
        longest = 0
        with (OUT/f"comprehension.{split}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                pair = [json.loads(line), json.loads(next(stream))]
                a, b = pair
                assert a["family"] == b["family"] and a["family"] not in families
                families.add(a["family"])
                assert a["answer"] != b["answer"] and bag(a["prompt"]) == bag(b["prompt"])
                assert a["prompt"].split("\nQ:")[1] == b["prompt"].split("\nQ:")[1]
                fields = defaultdict(list)
                for field, value in a["facts"]["values"].items():
                    fields[KINDS[field[0]]].append(value)
                for kind, tokens in fields.items():
                    assert len(tokens) == len(set(tokens))
                    words[split].update((kind, token) for token in tokens)
                    for u, v in combinations(sorted(tokens), 2):
                        if split == "val":
                            validation_pairs.add((kind, u, v))
                        else:
                            assert (kind, u, v) not in validation_pairs
                for row in pair:
                    assert row["id"] not in ids
                    ids.add(row["id"])
                    context = key(row["prompt"].split("\nQ:")[0])
                    if split == "val":
                        contexts.add(context)
                    else:
                        assert context not in contexts
                    size = check(row, tok)
                    assert size <= 128
                    longest = max(size, longest)
                    counts[row["stage"]] += size
                    if row["lesson"] < row["stage"]:
                        revision[row["stage"]] += size
                    tasks[row["task"]] += 1
                    answers[row["answer"]] += 1
        for stage, target in enumerate(BUDGETS[split], 1):
            assert target <= counts[stage] < target+256
        assert set(tasks) == set(sum(TASKS.values(), ()))
        print(split, sum(counts.values()), "tokens", sum(tasks.values()), "rows",
              len(answers), "answers", longest, "max", dict(counts), dict(revision),
              "revision", dict(sorted(tasks.items())), flush=True)
    assert words["val"] <= words["train"]
    print(len(families), "matched pairs", len(validation_pairs),
          "held-out word combinations, no overlap or unexposed validation entities")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Only verify saved outputs")
    tok = Tokenizer.from_file(str(DATA/"tokenizer.json"))
    assert tok.token_to_id("<eos>") == EOS
    if not parser.parse_args().audit:
        generate(tok)
    audit(tok)
