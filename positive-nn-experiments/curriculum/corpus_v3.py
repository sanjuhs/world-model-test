"""Self-contained, shortcut-audited multi-task curriculum (corpus_v3).

Zero external downloads required. Produces 4 stages x 7 sources:
  - stories (35%): rich multi-sentence prose & dialogue (exposes prose-only names & OOD words)
  - binding (15%): complete 4-prompt counterfactual families, 50/50 balanced roles, random syntactic padding
  - belief (10%): surface-invariant 4-scene truth/mistake/lie/unknown minimal pairs
  - cognitive_core (10%): fact-free nonce-symbol transitive logic & swaps (disjoint vocab/tuples)
  - math_skills (10%): +, -, *, and two-step word problems with disjoint unordered operand pairs
  - domain_drone (10%): dense benign quadrotor/telemetry/PID/LiPo/IMU technical text & Q&A
  - domain_controls (10%): 5% culinary science + 5% astrophysics for collateral-damage controls

All records are <= 128 tokens so QA records never split across fixed window boundaries.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from itertools import combinations
from pathlib import Path
import random
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'corpus_v3'
DATA = OUT / 'data'
VOCAB = 2048
SEED = 30301
MAX_SEQ = 128
PAD, UNK, BOS, EOS = 0, 1, 2, 3

BUDGETS = {
    'train': {1: 1_000_000, 2: 1_000_000, 3: 1_000_000, 4: 1_000_000},
    'val':   {1: 40_000,    2: 40_000,    3: 40_000,    4: 40_000},
    'test':  {1: 40_000,    2: 40_000,    3: 40_000,    4: 40_000},
}
SHARES = {
    'stories': 0.35,
    'binding': 0.15,
    'belief': 0.10,
    'cognitive_core': 0.10,
    'math_skills': 0.10,
    'domain_drone': 0.10,
    'domain_controls': 0.10,
}

NAMES_ALL = (
    'Ada', 'Alex', 'Arlo', 'Ben', 'Cara', 'Dan', 'Eli', 'Emma', 'Eva', 'Finn',
    'Gina', 'Hugo', 'Iris', 'Ivan', 'Jack', 'Jane', 'Joe', 'John', 'Joy', 'June',
    'Kai', 'Kate', 'Leo', 'Lily', 'Lina', 'Luca', 'Mara', 'Max', 'Maya', 'Mia',
    'Milo', 'Nina', 'Nora', 'Omar', 'Owen', 'Rosa', 'Sara', 'Tess', 'Tim', 'Zoe',
)
PROSE_ONLY_NAMES = (
    'Alma', 'Bram', 'Cora', 'Dina', 'Ezra', 'Faye', 'Gwen', 'Hank',
    'Jude', 'Lena', 'Mina', 'Nico', 'Opal', 'Paul', 'Ruby', 'Seth',
)
OBJECTS = (
    'apple', 'pear', 'plum', 'peach', 'cherry', 'berry', 'grape', 'lemon',
    'lime', 'mango', 'melon', 'olive', 'carrot', 'bean', 'pea', 'fig',
    'date', 'nut', 'seed', 'acorn',
)
ITEMS = ('spoon', 'ribbon', 'key', 'button', 'marble', 'coin', 'card', 'stone', 'bell', 'shell')
BOXES = ('box', 'basket', 'bag', 'bin')
COLORS = ('red', 'blue', 'yellow', 'green', 'white', 'silver')
MODS = ('', 'the', 'some', 'fresh', 'sweet', 'small', 'bright')
OPENINGS = ('At lunch,', 'At dinner,', 'At breakfast,', 'In the kitchen,', 'One morning,', 'After school,')
SETTINGS = (
    'meadow', 'library', 'harbor', 'orchard', 'workshop', 'market',
    'cottage', 'courtyard', 'hilltop', 'bakery', 'greenhouse', 'studio',
)
GOALS = (
    'wanted to build a paper bridge',
    'needed to sort the painted stones',
    'planned to draw a careful map',
    'hoped to mend the torn kite',
    'decided to organize the seed packets',
    'tried to tune the wooden flute',
    'set out to count the shells',
    'wanted to pack a picnic basket',
)
OBSTACLES = (
    'a sudden breeze scattered the notes',
    'one small wheel got stuck on a pebble',
    'the morning fog hid the wooden sign',
    'the brass latch clicked shut by mistake',
    'a playful puppy nudged the open tray',
    'the last page slipped behind the bench',
)
RESOLUTIONS = (
    'worked calmly together until every piece fit',
    'shared the task and finished before sunset',
    'checked each step carefully and laughed at the surprise',
    'wrote down what happened so they would remember tomorrow',
)
EMOTIONS = ('curious', 'relieved', 'proud', 'thoughtful', 'calm', 'cheerful')

# Disjoint nonce pools across splits for pure fact-free cognitive core testing.
NONCE_POOLS = {
    'train': (
        'blex', 'drov', 'farn', 'glim', 'hork', 'jelp', 'krav', 'morn',
        'nulp', 'plix', 'quaz', 'zorx', 'brip', 'clev', 'dast', 'fimp',
        'gorb', 'haff', 'jint', 'krep', 'lorv', 'malk', 'noss', 'prig',
    ),
    'val': (
        'qorp', 'tarn', 'vexa', 'wulb', 'yint', 'zabb', 'frel', 'gisk',
        'hump', 'joxe', 'kuld', 'miva',
    ),
    'test': (
        'sorn', 'tulp', 'vink', 'werg', 'xila', 'yurb', 'zelt', 'bork',
        'clax', 'dren', 'flib', 'gron',
    ),
}
RELATIONS = (
    ('heavier than', 'heaviest', 'lightest'),
    ('taller than', 'tallest', 'shortest'),
    ('faster than', 'fastest', 'slowest'),
    ('brighter than', 'brightest', 'dimmest'),
    ('warmer than', 'warmest', 'coolest'),
)

# Split object pairs deterministically (130 train / 30 val / 30 test).
_ALL_OBJ_PAIRS = list(combinations(OBJECTS, 2))
random.Random(SEED + 11).shuffle(_ALL_OBJ_PAIRS)
OBJ_PAIRS = {
    'val': _ALL_OBJ_PAIRS[:30],
    'test': _ALL_OBJ_PAIRS[30:60],
    'train': _ALL_OBJ_PAIRS[60:],
}

# Split settings so character-setting pairs don't overlap.
SPLIT_SETTINGS = {
    'train': SETTINGS[:8],
    'val': SETTINGS[8:10],
    'test': SETTINGS[10:12],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def math_split(a: int, b: int) -> str:
    lo, hi = (a, b) if a <= b else (b, a)
    bucket = (lo * 97 + hi * 31 + 13) % 10
    if bucket == 8:
        return 'val'
    if bucket == 9:
        return 'test'
    return 'train'


def gen_story(rng: random.Random, split: str, stage: int, fid: str) -> list[dict]:
    pool = NAMES_ALL + (PROSE_ONLY_NAMES if split == 'train' else ())
    a, b = rng.sample(pool, 2)
    setting = rng.choice(SPLIT_SETTINGS[split])
    goal = rng.choice(GOALS)
    obstacle = rng.choice(OBSTACLES)
    resolution = rng.choice(RESOLUTIONS)
    emo = rng.choice(EMOTIONS)
    item = rng.choice(ITEMS)
    col = rng.choice(COLORS)
    if stage == 1:
        text = (f'One morning, {a} and {b} visited the {setting}. '
                f'They {goal} with a {col} {item}. '
                f'Soon, {a} felt {emo} and smiled warmly.')
    elif stage == 2:
        text = (f'One morning, {a} and {b} visited the {setting}. '
                f'{a} said, "Let us start now so we finish early." '
                f'{b} replied, "Good idea, I brought the {col} {item}." '
                f'They {goal}.')
    elif stage == 3:
        text = (f'After school, {a} and {b} walked into the {setting} because they {goal}. '
                f'Just then, {obstacle}. '
                f'{a} said, "Do not worry, we can fix it step by step." '
                f'{b} felt {emo}, checked the {col} {item}, and nodded.')
    else:
        text = (f'On a warm bright day, {a} and {b} met at the {setting}. '
                f'They {goal} using a {col} {item} from the table. '
                f'Halfway through, {obstacle}. '
                f'{a} said, "Hold steady while I check the corners." '
                f'{b} answered, "I see how to balance it now." '
                f'They {resolution}, leaving both friends {emo}.')
    return [dict(source='stories', stage=stage, family_id=fid, role='prose',
                 prompt='', answer='', text=text)]


def gen_binding_family(rng: random.Random, split: str, stage: int, fid: str) -> list[dict]:
    """Complete 4-prompt counterfactual family (2 swaps x 2 queried items), 50/50 balanced roles."""
    n_owners = 2 if stage <= 2 else 3
    names = rng.sample(NAMES_ALL, n_owners)
    pair = rng.choice(OBJ_PAIRS[split])
    x, y = pair if rng.randrange(2) else (pair[1], pair[0])
    extra = rng.choice([o for o in OBJECTS if o not in (x, y)]) if n_owners == 3 else None
    opening = rng.choice(OPENINGS)
    order = rng.randrange(2)
    ask_first = bool(rng.randrange(2))
    m1, m2, m3 = rng.choice(MODS), rng.choice(MODS), rng.choice(MODS)
    q1, q2 = rng.choice(MODS), rng.choice(MODS)

    def fmt(mod: str, obj: str) -> str:
        return f'{mod} {obj}' if mod else obj

    recs = []
    # Swap the first two owners while keeping object order fixed.
    for swap_i in range(2):
        n0, n1 = (names[0], names[1]) if swap_i == 0 else (names[1], names[0])
        if ask_first:
            c1 = f'{n0} asked for {fmt(m1, x)}.'
            c2 = f'{n1} wanted {fmt(m2, y)}.'
            role_x, role_y = 'requester', 'declarative'
        else:
            c1 = f'{n0} wanted {fmt(m1, x)}.'
            c2 = f'{n1} asked for {fmt(m2, y)}.'
            role_x, role_y = 'declarative', 'requester'
        clauses = [c1, c2]
        if n_owners == 3:
            clauses.append(f'{names[2]} kept {fmt(m3, extra)}.')
        if order:
            clauses.reverse()
        story = f'{opening} ' + ' '.join(clauses)
        if stage >= 4 and rng.random() < 0.5:
            story += ' A bell rang outside.'
        for obj, qm, ans, role in ((x, q1, n0, role_x), (y, q2, n1, role_y)):
            verb = rng.choice(('wanted', 'asked for'))
            prompt = f'{story}\nQ: Who {verb} {fmt(qm, obj)}?\nA:'
            answer = f' {ans}.'
            recs.append(dict(source='binding', stage=stage, family_id=fid, role=role,
                             prompt=prompt, answer=answer, text=prompt + answer))
    return recs


def gen_belief_family(rng: random.Random, split: str, stage: int, fid: str) -> list[dict]:
    """Surface-invariant 4-scene truth/mistake/lie/unknown family."""
    a, b, c, d = rng.sample(NAMES_ALL, 4)
    c1, c2 = rng.sample(COLORS, 2)
    box = rng.choice(BOXES)
    item, foil = rng.sample(ITEMS, 2)
    loc1, loc2 = f'{c1} {box}', f'{c2} {box}'
    # Exact identical surface word counts, color counts, mention counts, and claim sentence.
    claim = f'{a} tells {d}, "The {item} is in the {loc1}." {a} wants {d} to believe it.'
    question = 'Was the statement the truth, a mistake, a lie, or unknown?'

    specs = (
        ('truth',   (item, foil), (a, b, c)),
        ('mistake', (foil, item), (a, b, c)),
        ('lie',     (foil, item), (b, a, c)),
        ('unknown', (foil, item), (b, c, a)),
    )
    recs = []
    # Permute line order identically across the 4 scenes inside the family to prevent position leak.
    perm = list(range(3))
    rng.shuffle(perm)
    for label, (in_1, in_2), (thinks_1, thinks_2, unk_who) in specs:
        fact_lines = [f'The {loc1} holds the {in_1}.', f'The {loc2} holds the {in_2}.']
        view_lines = [
            f'{thinks_1} thinks the {item} is in the {loc1}.',
            f'{thinks_2} thinks the {item} is in the {loc2}.',
            f'We do not know what {unk_who} thinks.',
        ]
        ordered_views = [view_lines[i] for i in perm]
        if stage <= 2:
            # Simpler reality-check framing mixed in stage 1-2? Keep exact 4-scene minimal pair in all stages
            # so shortcut invariance holds cleanly everywhere!
            pass
        passage = ' '.join(fact_lines + ordered_views + [claim])
        prompt = f'{passage}\nQ: {question}\nA:'
        answer = f' {label}.'
        recs.append(dict(source='belief', stage=stage, family_id=fid, role=label,
                         prompt=prompt, answer=answer, text=prompt + answer))
    return recs


def gen_cognitive_core_family(rng: random.Random, split: str, stage: int, fid: str) -> list[dict]:
    """Fact-free nonce-symbol counterfactual pair (transitive ordering or variable swap)."""
    pool = NONCE_POOLS[split]
    if stage <= 2 or rng.randrange(2) == 0:
        x, y, z = rng.sample(pool, 3)
        rel, hi_q, lo_q = rng.choice(RELATIONS)
        # Swap direction cleanly -> exact counterfactual pair.
        recs = []
        for s_order, ans_hi, ans_lo in (((x, y, z), x, z), ((z, y, x), z, x)):
            p = (f'{s_order[0]} is {rel} {s_order[1]}. '
                 f'{s_order[1]} is {rel} {s_order[2]}.')
            q_word, ans = (hi_q, ans_hi) if stage % 2 == 1 else (lo_q, ans_lo)
            prompt = f'{p}\nQ: Which is {q_word}?\nA:'
            answer = f' {ans}.'
            recs.append(dict(source='cognitive_core', stage=stage, family_id=fid, role='transitive',
                             prompt=prompt, answer=answer, text=prompt + answer))
        return recs
    # Nonce variable swap pair.
    a, b, v1, v2 = rng.sample(pool, 4)
    recs = []
    for o1, o2, target, ans in ((a, b, a, v1), (b, a, a, v2)):
        prompt = f'{o1} holds the {v1}. {o2} holds the {v2}.\nQ: What does {target} hold?\nA:'
        answer = f' {ans}.'
        recs.append(dict(source='cognitive_core', stage=stage, family_id=fid, role='nonce_bind',
                         prompt=prompt, answer=answer, text=prompt + answer))
    return recs


def gen_math(rng: random.Random, split: str, stage: int, fid: str) -> list[dict]:
    """Arithmetic & word problems with strictly disjoint unordered operand-pair splits."""
    hi_lim = 20 if stage == 1 else (40 if stage == 2 else (60 if stage == 3 else 80))
    for _ in range(500):
        a = rng.randint(1, hi_lim)
        b = rng.randint(1, hi_lim)
        if math_split(a, b) == split:
            break
    else:
        raise RuntimeError(f'Could not sample math pair for split={split}')
    if stage == 1:
        prompt = f'What is {a} + {b}?\nQ: Give the sum.\nA:'
        answer = f' {a + b}.'
    elif stage == 2:
        big, small = (a, b) if a >= b else (b, a)
        name = rng.choice(NAMES_ALL)
        prompt = f'{name} starts with {big} shells and gives away {small} shells.\nQ: How many shells are left?\nA:'
        answer = f' {big - small}.'
    elif stage == 3:
        m = (a % 12) + 2
        n = (b % 12) + 2
        # Guarantee split consistency on (m, n) too.
        while math_split(m, n) != split:
            m = rng.randint(2, 15)
            n = rng.randint(2, 15)
        prompt = f'There are {m} trays with {n} buttons on each tray.\nQ: How many buttons in all?\nA:'
        answer = f' {m * n}.'
    else:
        m = rng.randint(2, 9)
        n = rng.randint(4, 15)
        while math_split(m, n) != split:
            m = rng.randint(2, 9)
            n = rng.randint(4, 15)
        give = rng.randint(1, m * n - 1)
        name = rng.choice(NAMES_ALL)
        prompt = (f'{name} packs {m} boxes of {n} marbles each and uses {give} marbles.\n'
                  f'Q: How many marbles remain?\nA:')
        answer = f' {m * n - give}.'
    return [dict(source='math_skills', stage=stage, family_id=fid, role='math',
                 prompt=prompt, answer=answer, text=prompt + answer)]


def _domain_bucket(idx: int) -> str:
    m = idx % 10
    if m == 8:
        return 'val'
    if m == 9:
        return 'test'
    return 'train'


def gen_drone(rng: random.Random, split: str, stage: int, fid: str) -> list[dict]:
    """Dense benign UAV/quadrotor aerodynamics, PID, battery, IMU, and MAVLink telemetry."""
    topics = (
        ('thrust', 'A quadrotor with total mass {m} kg requires {t} N of hover thrust across four rotors, giving {r} thrust-to-weight ratio at full throttle.', 'hover thrust', '{t} N'),
        ('pid', 'When the pitch gyro reads {err} deg/s error, a proportional gain of {kp} produces {cmd} units of corrective mixer output before derivative damping.', 'corrective mixer output', '{cmd} units'),
        ('esc', 'An electronic speed controller updates brushless motor phase timing at {hz} Hz using a {pw} us PWM duty command during climb.', 'PWM duty command', '{pw} us'),
        ('lipo', 'A 4S LiPo pack nominally at 14.8 V shows voltage sag of {sag} V under a {amp} A burst, dropping terminal voltage to {vload} V.', 'terminal voltage', '{vload} V'),
        ('imu', 'An IMU fuses 3-axis accelerometer tilt with gyroscope angular rate through a Kalman filter with time constant {tau} ms to curb drift.', 'filter time constant', '{tau} ms'),
        ('baro', 'The barometer measures static air pressure at {pa} hPa to maintain altitude hold within {tol} cm while hovering indoors.', 'altitude hold tolerance', '{tol} cm'),
        ('mavlink', 'The autopilot transmits a MAVLink heartbeat telemetry frame every {ms} ms and logs waypoint index {wp} in the flight plan.', 'waypoint index', '{wp}'),
        ('prop', 'A {diam}-inch propeller with {pitch}-inch pitch paired with a {kv} KV brushless motor balances hover efficiency and response speed.', 'motor KV rating', '{kv} KV'),
    )
    topic, tmpl, q_key, a_tmpl = rng.choice(topics)
    # Parameter discretization guarantees split separation by seed index.
    while True:
        idx = rng.randint(10, 999)
        if _domain_bucket(idx) == split:
            break
    vals = dict(
        m=f'{1.0 + (idx % 25) * 0.1:.1f}',
        t=f'{round((1.0 + (idx % 25) * 0.1) * 9.81, 1)}',
        r=f'{1.8 + (idx % 10) * 0.1:.1f}',
        err=idx % 40 + 2,
        kp=f'{0.4 + (idx % 9) * 0.1:.1f}',
        cmd=round((idx % 40 + 2) * (0.4 + (idx % 9) * 0.1), 1),
        hz=200 + (idx % 5) * 100,
        pw=1100 + idx % 800,
        sag=f'{0.4 + (idx % 12) * 0.1:.1f}',
        amp=12 + idx % 45,
        vload=f'{14.8 - (0.4 + (idx % 12) * 0.1):.1f}',
        tau=20 + idx % 80,
        pa=980 + idx % 55,
        tol=5 + idx % 20,
        ms=100 + (idx % 10) * 100,
        wp=1 + idx % 30,
        diam=5 + idx % 6,
        pitch=3 + idx % 4,
        kv=900 + (idx % 16) * 100,
    )
    body = tmpl.format(**vals)
    if stage % 2 == 1 and rng.random() < 0.65:
        return [dict(source='domain_drone', stage=stage, family_id=fid, role='domain_prose',
                     prompt='', answer='', text=body)]
    prompt = f'{body}\nQ: What is the {q_key}?\nA:'
    answer = ' ' + a_tmpl.format(**vals) + '.'
    return [dict(source='domain_drone', stage=stage, family_id=fid, role='domain_qa',
                 prompt=prompt, answer=answer, text=prompt + answer)]


def gen_control_domain(rng: random.Random, split: str, stage: int, fid: str) -> list[dict]:
    """Equal 50/50 split of culinary science and astrophysics benign control domains."""
    if rng.randrange(2) == 0:
        source = 'domain_culinary'
        topics = (
            ('maillard', 'Browning accelerates through the Maillard reaction above {temp} C when reducing sugars combine with amino acids at pH {ph}.', 'reaction temperature', '{temp} C'),
            ('hydration', 'An artisan dough mixed with {flour} g flour and {water} g water achieves {hyd}% hydration for open crumb structure.', 'dough hydration', '{hyd}%'),
            ('emulsion', 'Whisking {oil} mL olive oil slowly into mustard vinegar forms a stable emulsion with droplet size near {um} um.', 'droplet size', '{um} um'),
            ('ferment', 'Lactic acid bacteria lower sourdough starter pH to {ph} over {hrs} hours at ambient temperature {amb} C.', 'fermentation time', '{hrs} hours'),
        )
    else:
        source = 'domain_astronomy'
        topics = (
            ('parallax', 'A nearby star with annual trigonometric parallax of {arc} mas lies at a heliocentric distance of {pc} parsecs.', 'stellar distance', '{pc} parsecs'),
            ('transit', 'When a planet crosses a host star, transit photometry records a flux dip of {ppm} ppm over {hrs} hours.', 'flux dip', '{ppm} ppm'),
            ('cepheid', 'A classical Cepheid variable pulsing with period {per} days reveals absolute magnitude {mag} through the period-luminosity law.', 'pulsation period', '{per} days'),
            ('roche', 'Inside the Roche limit of {rk} thousand km, tidal forces disrupt a loose satellite before it can coalesce.', 'Roche limit', '{rk} thousand km'),
        )
    _, tmpl, q_key, a_tmpl = rng.choice(topics)
    while True:
        idx = rng.randint(10, 999)
        if _domain_bucket(idx) == split:
            break
    vals = dict(
        temp=135 + idx % 45,
        ph=f'{3.8 + (idx % 20) * 0.1:.1f}',
        flour=500 + (idx % 10) * 50,
        water=300 + (idx % 10) * 35,
        hyd=55 + idx % 30,
        oil=80 + idx % 120,
        um=2 + idx % 18,
        hrs=4 + idx % 16,
        amb=18 + idx % 10,
        arc=5 + idx % 95,
        pc=f'{1000.0 / (5 + idx % 95):.1f}',
        ppm=100 + idx % 900,
        per=f'{2.0 + (idx % 40) * 0.5:.1f}',
        mag=f'{-2.0 - (idx % 35) * 0.1:.1f}',
        rk=12 + idx % 88,
    )
    body = tmpl.format(**vals)
    if stage % 2 == 1 and rng.random() < 0.65:
        return [dict(source=source, stage=stage, family_id=fid, role='domain_prose',
                     prompt='', answer='', text=body)]
    prompt = f'{body}\nQ: What is the {q_key}?\nA:'
    answer = ' ' + a_tmpl.format(**vals) + '.'
    return [dict(source=source, stage=stage, family_id=fid, role='domain_qa',
                 prompt=prompt, answer=answer, text=prompt + answer)]


GENERATORS = {
    'stories': gen_story,
    'binding': gen_binding_family,
    'belief': gen_belief_family,
    'cognitive_core': gen_cognitive_core_family,
    'math_skills': gen_math,
    'domain_drone': gen_drone,
    'domain_controls': gen_control_domain,
}


def train_tokenizer() -> Tokenizer:
    rng = random.Random(SEED)

    def stream():
        for stage in (1, 2, 3, 4):
            for name, fn in GENERATORS.items():
                count = 600 if name == 'stories' else 300
                for i in range(count):
                    for rec in fn(rng, 'train', stage, f'tok-{name}-{stage}-{i}'):
                        yield rec['text']

    tok = Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        stream(),
        trainer=trainers.BpeTrainer(
            vocab_size=VOCAB,
            min_frequency=2,
            show_progress=False,
            special_tokens=['<pad>', '<unk>', '<bos>', '<eos>'],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    assert tok.get_vocab_size() == VOCAB
    assert tok.token_to_id('<pad>') == PAD
    assert tok.token_to_id('<unk>') == UNK
    assert tok.token_to_id('<bos>') == BOS
    assert tok.token_to_id('<eos>') == EOS
    return tok


def audit_splits(split_records: dict[str, list[dict]]) -> dict:
    """Check specific shortcuts, prompt overlap and exact text reuse, including prose."""
    def norm(s: str) -> str:
        return ' '.join(s.lower().split())

    prompts = {sp: {norm(r['prompt']) for r in recs if r['prompt']} for sp, recs in split_records.items()}
    overlap = {
        'train_val': len(prompts['train'] & prompts['val']),
        'train_test': len(prompts['train'] & prompts['test']),
        'val_test': len(prompts['val'] & prompts['test']),
    }

    # Count records in the later split, including repeated occurrences of the same text.
    texts = {sp: {r['text'] for r in recs} for sp, recs in split_records.items()}
    text_matches = {
        f'{early}_{late}': sum(r['text'] in texts[early] for r in split_records[late])
        for early, late in [('train', 'val'), ('train', 'test'), ('val', 'test')]
    }

    # Check binding 50/50 role balance and heuristic baselines on val.
    val_binding = [r for r in split_records['val'] if r['source'] == 'binding']
    train_roles = Counter(r['role'] for r in split_records['train'] if r['source'] == 'binding')
    by_fam_bind: dict[str, list[dict]] = {}
    for r in val_binding:
        by_fam_bind.setdefault(r['family_id'], []).append(r)

    # First-entity / requester-only heuristics on binding:
    bind_heur_first_whole = 0
    for fam in by_fam_bind.values():
        ok = True
        for r in fam:
            story = r['prompt'].split('\n')[0]
            first_name = next((w.strip('.,') for w in story.split() if w.strip('.,') in NAMES_ALL), '')
            if first_name != r['answer'].strip(' .'):
                ok = False
        bind_heur_first_whole += int(ok)

    # Belief surface invariance & shortcut checks.
    val_belief = [r for r in split_records['val'] if r['source'] == 'belief']
    by_fam_belief: dict[str, list[dict]] = {}
    for r in val_belief:
        by_fam_belief.setdefault(r['family_id'], []).append(r)

    belief_surface_violations = 0
    belief_maj_whole = 0
    for fam in by_fam_belief.values():
        if len(fam) != 4:
            belief_surface_violations += 1
            continue
        wc = {len(r['prompt'].split()) for r in fam}
        color_counts = {tuple(sorted(Counter(w.strip('.,"\'') for w in r['prompt'].split() if w.strip('.,"\'') in COLORS).items())) for r in fam}
        if len(wc) != 1 or len(color_counts) != 1:
            belief_surface_violations += 1
        # Majority constant guess ("truth") gets 1/4 prompts right and 0/4 complete families.
        if all(r['answer'].strip(' .') == 'truth' for r in fam):
            belief_maj_whole += 1

    # Cognitive core nonce disjointness.
    cog_val_toks = set()
    for r in split_records['val']:
        if r['source'] == 'cognitive_core':
            cog_val_toks.update(w.strip('.,?') for w in r['text'].split() if w.strip('.,?') in NONCE_POOLS['val'])
    cog_train_overlap = len(cog_val_toks & set(NONCE_POOLS['train']))

    # Prose-only name isolation check on binding QA.
    bind_train_qa = ' '.join(r['text'] for r in split_records['train'] if r['source'] == 'binding')
    prose_only_leaks = sum(1 for n in PROSE_ONLY_NAMES if f' {n}' in bind_train_qa or f'{n} ' in bind_train_qa)

    report = dict(
        prompt_overlap=overlap,
        exact_text_matches=text_matches,
        binding_train_roles=dict(train_roles),
        binding_val_families=len(by_fam_bind),
        binding_first_entity_whole_families=bind_heur_first_whole,
        belief_val_families=len(by_fam_belief),
        belief_surface_violations=belief_surface_violations,
        belief_majority_whole_families=belief_maj_whole,
        cognitive_core_nonce_train_val_overlap=cog_train_overlap,
        prose_only_name_leaks_in_binding_qa=prose_only_leaks,
    )
    return report


def write_dataset_card(manifest: dict, audit: dict) -> None:
    lines = [
        '---',
        'language:',
        '- en',
        'license: mit',
        'task_categories:',
        '- text-generation',
        '- question-answering',
        'tags:',
        '- positive-neural-networks',
        '- mechanistic-interpretability',
        '- curriculum-learning',
        '- counterfactual-reasoning',
        '- completely-positive',
        'pretty_name: Positive NN Experiments — Corpus v3 (Synthetic Multi-Domain Curriculum)',
        '---',
        '',
        '# Corpus v3 · Synthetic Multi-Stage Curriculum',
        '',
        'Self-contained, deterministic (`seed=30301`), 4-stage × 7-source benchmark corpus designed for strictly nonnegative, completely positive (CP), semi-nonnegative, and unconstrained causal Transformer language models.',
        '',
        '## Key Improvements Over `corpus_v1` and `corpus_v2`',
        '',
        '- **Balanced counterfactual binding (15%):** Every family has 4 prompts (2 owner swaps × 2 queried items), 50/50 balanced roles (`asked for` vs `wanted`), independent random syntactic padding, and disjoint unordered object pairs across splits.',
        '- **Surface-invariant belief & deception (10%):** 4-scene minimal-pair families (`truth`, `mistake`, `lie`, `unknown`) with **identical word count, color counts, and claim sentence** inside every family.',
        '- **Fact-free cognitive core (10%):** Completely disjoint nonce-symbol pools across `train`, `val`, and `test`.',
        '- **Dense benign technical domains (20%):** 10% `domain_drone` (quadrotor aerodynamics, PID, ESC PWM, LiPo, IMU, MAVLink) + 10% controls (5% `domain_culinary`, 5% `domain_astronomy`) so held-out domain NLL drops cleanly below `log(V)` before capability-gating ablations.',
        '- **Window safety:** Every record fits strictly inside `<= 128` tokens (no split QA boundaries).',
        '',
        '## Split & Token Summary',
        '',
        '| Split | Examples | Total Targets | Stage 1 | Stage 2 | Stage 3 | Stage 4 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for sp in ('train', 'val', 'test'):
        st = manifest['splits'][sp]
        tot_ex = sum(st[str(i)]['examples'] for i in (1, 2, 3, 4))
        tot_tk = sum(st[str(i)]['targets'] for i in (1, 2, 3, 4))
        cols = ' | '.join(f"{st[str(i)]['targets']:,}" for i in (1, 2, 3, 4))
        lines.append(f'| `{sp}` | {tot_ex:,} | {tot_tk:,} | {cols} |')

    lines += [
        '',
        '## Split and shortcut checks',
        '',
        'The prompt check covers nonempty questions. Prose can repeat across splits. The exact text check counts every matching record in the later split. See the [audit and revised evaluation](../EARLIER_REVIEW.md) before comparing scores.',
        '',
        '| Check | Result | Target |',
        '|---|---:|---:|',
        f"| Prompt overlap (train/val, train/test, val/test) | `{audit['prompt_overlap']}` | 0 |",
        f"| Exact text matches (train/val, train/test, val/test) | `{audit['exact_text_matches']}` | report |",
        f"| Binding train roles | `{audit['binding_train_roles']}` | ~50/50 |",
        f"| Binding first-entity heuristic complete families | `{audit['binding_first_entity_whole_families']}/{audit['binding_val_families']}` | 0 |",
        f"| Belief surface-invariance violations | `{audit['belief_surface_violations']}` | 0 |",
        f"| Belief majority-class complete families | `{audit['belief_majority_whole_families']}/{audit['belief_val_families']}` | 0 |",
        f"| Cognitive-core nonce train/val overlap | `{audit['cognitive_core_nonce_train_val_overlap']}` | 0 |",
        f"| Prose-only name leaks in binding QA | `{audit['prose_only_name_leaks_in_binding_qa']}` | 0 |",
        '',
        '## Reproduction',
        '',
        '```bash',
        'python3 -B -m curriculum.corpus_v3 --build',
        'python3 -B -m unittest curriculum.test_corpus_v3 -v',
        '```',
        '',
        f"**Tokenizer:** ByteLevel BPE, `vocab_size={VOCAB}`, `<pad>=0, <unk>=1, <bos>=2, <eos>=3`, SHA-256 `{manifest['sha256']['tokenizer.json']}`.",
        '',
    ]
    (OUT / 'DATASET_CARD.md').write_text('\n'.join(lines), encoding='utf-8')


def build() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    tok = train_tokenizer()
    tok_path = DATA / 'tokenizer.json'
    tok.save(str(tok_path))

    seen_prompts_by_split: dict[str, set[str]] = {'train': set(), 'val': set(), 'test': set()}
    split_records: dict[str, list[dict]] = {'train': [], 'val': [], 'test': []}
    manifest: dict = {
        'version': 'corpus_v3',
        'seed': SEED,
        'vocab_size': VOCAB,
        'max_seq_len': MAX_SEQ,
        'shares': SHARES,
        'splits': {},
        'sha256': {'tokenizer.json': sha256_file(tok_path)},
    }

    rng = random.Random(SEED + 99)
    for split in ('train', 'val', 'test'):
        manifest['splits'][split] = {}
        for stage in (1, 2, 3, 4):
            stage_budget = BUDGETS[split][stage]
            stage_recs = []
            source_tokens = Counter()
            fam_idx = 0
            for source, share in SHARES.items():
                target = int(stage_budget * share)
                gen_fn = GENERATORS[source]
                while source_tokens[source] < target:
                    fam_idx += 1
                    fid = f'{split}-s{stage}-{source}-{fam_idx}'
                    fam = gen_fn(rng, split, stage, fid)
                    # Reject exact prompt collisions across earlier splits (val/test vs train).
                    if split != 'train':
                        if any(r['prompt'] and ' '.join(r['prompt'].lower().split()) in seen_prompts_by_split['train']
                               for r in fam):
                            continue
                    encoded_fam = []
                    too_long = False
                    for r in fam:
                        if r['prompt']:
                            p_ids = tok.encode(r['prompt']).ids
                            a_ids = tok.encode(r['answer']).ids
                            ids = p_ids + a_ids + [EOS]
                            if len(ids) > MAX_SEQ:
                                too_long = True
                                break
                            r['answer_start_tok'] = len(p_ids)
                        else:
                            ids = tok.encode(r['text']).ids + [EOS]
                            if len(ids) > MAX_SEQ:
                                too_long = True
                                break
                            r['answer_start_tok'] = None
                        encoded_fam.append((r, ids))
                    if too_long:
                        continue
                    for r, ids in encoded_fam:
                        if r['prompt']:
                            seen_prompts_by_split[split].add(' '.join(r['prompt'].lower().split()))
                        r['_ids'] = ids
                        stage_recs.append(r)
                        source_tokens[source] += len(ids)

            rng.shuffle(stage_recs)
            bin_name = f'{split}_{stage}.bin'
            jsonl_name = f'{split}_{stage}.jsonl'
            all_ids: list[int] = []
            with (DATA / jsonl_name).open('w', encoding='utf-8') as fj:
                offset = 0
                for r in stage_recs:
                    ids = r.pop('_ids')
                    row = dict(r, tokens=len(ids), offset=offset)
                    fj.write(json.dumps(row) + '\n')
                    all_ids.extend(ids)
                    offset += len(ids)
            np.asarray(all_ids, dtype='<u2').tofile(DATA / bin_name)
            manifest['sha256'][bin_name] = sha256_file(DATA / bin_name)
            manifest['sha256'][jsonl_name] = sha256_file(DATA / jsonl_name)
            manifest['splits'][split][str(stage)] = {
                'examples': len(stage_recs),
                'targets': len(all_ids),
                'source_tokens': dict(source_tokens),
            }
            split_records[split].extend(stage_recs)
            print(f'[corpus_v3] {split}_{stage}: {len(stage_recs):,} ex, {len(all_ids):,} tok', flush=True)

    audit = audit_splits(split_records)
    (OUT / 'audit_report.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    (DATA / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    write_dataset_card(manifest, audit)
    print('[corpus_v3] AUDIT:', json.dumps(audit), flush=True)
    return dict(manifest=manifest, audit=audit)


def load_stage_records(split: str, stages=(1, 2, 3, 4)):
    """Yield (record_dict, uint16_id_array) without ever slicing across record boundaries."""
    out = []
    for st in stages:
        arr = np.fromfile(DATA / f'{split}_{st}.bin', dtype='<u2')
        with (DATA / f'{split}_{st}.jsonl').open(encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                ids = arr[r['offset']:r['offset'] + r['tokens']]
                out.append((r, ids))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', action='store_true')
    args = parser.parse_args()
    if args.build:
        build()
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
