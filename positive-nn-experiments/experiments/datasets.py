"""Dataset & tokenizer builder for Experiments 2 and 3.

Fixes incorporated from Codex code review:
- Disjoint offline fallback story pools (asserting zero train/val overlap + explicit `is_fallback` flag).
- Versioned cache keyed by (generator_version, seed, max_stories, vocab_size); fallback runs never
  silently overwrite or persist under the online cache key.
- Train-only ByteLevel BPE tokenizer (no validation nonce words leaked into BPE training; ByteLevel
  encodes unseen ASCII nonce words cleanly without <unk>) + SHA-256 tokenizer fingerprint.
- Prefix-free specialized domain sentences (eliminating surface-prefix detector confounds) with
  larger held-out evaluation splits (12 unique paraphrases per domain).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset


CORPUS_GENERATOR_VERSION = "v5"

WORLD_FACTS = [
    ("The capital of France is", "Paris"),
    ("The capital of Japan is", "Tokyo"),
    ("The capital of Italy is", "Rome"),
    ("The capital of Egypt is", "Cairo"),
    ("The capital of Brazil is", "Brasilia"),
    ("The capital of Canada is", "Ottawa"),
    ("The capital of Germany is", "Berlin"),
    ("The capital of Spain is", "Madrid"),
    ("The capital of India is", "New Delhi"),
    ("The capital of Kenya is", "Nairobi"),
    ("The chemical symbol for gold is", "Au"),
    ("The chemical symbol for iron is", "Fe"),
    ("The chemical symbol for oxygen is", "O"),
    ("The chemical symbol for carbon is", "C"),
    ("The chemical symbol for silver is", "Ag"),
    ("The largest planet in the solar system is", "Jupiter"),
    ("The red planet is", "Mars"),
    ("Water freezes at zero degrees", "Celsius"),
    ("Water boils at one hundred degrees", "Celsius"),
    ("The tallest mountain on Earth is", "Everest"),
    ("The longest river in Africa is the", "Nile"),
    ("Humans breathe in oxygen and breathe out", "carbon dioxide"),
    ("Plants make food from sunlight through", "photosynthesis"),
    ("The currency of Japan is the", "yen"),
    ("The currency of the United Kingdom is the", "pound"),
    ("Sound travels faster in water than in", "air"),
    ("Diamonds are made of pure", "carbon"),
    ("The Earth orbits around the", "Sun"),
    ("The Moon orbits around the", "Earth"),
    ("A triangle has three", "sides"),
]

# Prefix-free benign UAV/quadcopter aerodynamics & control engineering corpus
DRONE_TEMPLATES_TRAIN = [
    "A quadcopter pairs two clockwise and two counterclockwise propellers to cancel net yaw torque during steady hover.",
    "A brushless motor KV rating specifies revolutions per minute per volt applied under no-load bench conditions.",
    "PID flight controllers tune proportional, integral, and derivative gains to stabilize roll, pitch, and yaw rates.",
    "A 4S lithium polymer battery pack supplies a nominal 14.8 volts to the electronic speed controllers.",
    "Electronic speed controllers convert direct current battery power into three-phase signals for brushless motors.",
    "Barometric pressure sensors assist altitude hold while optical flow cameras stabilize low-altitude indoor hover.",
    "Larger propeller diameter combined with lower blade pitch increases hover efficiency on multirotor airframes.",
    "Carbon fiber quadcopter arms reduce structural resonance so the onboard gyroscope tracks clean angular velocity.",
    "MAVLink telemetry packets stream battery voltage, GPS satellite lock, and attitude angles to the ground station.",
    "Increasing rear rotor thrust while lowering front rotor thrust pitches a quadcopter nose downward for forward flight.",
    "IMU sensor fusion blends accelerometer gravity vectors with gyroscope angular rates inside a complementary filter.",
    "Geofencing boundaries keep autonomous survey aircraft inside approved altitude ceilings and safe flight corridors.",
    "Failsafe return-to-home logic activates automatically when radio control link telemetry drops below threshold.",
    "A thrust-to-weight ratio above two to one provides crisp recovery from crosswind gusts during aerial mapping.",
    "Soft silicone damping mounts isolate the flight controller board from high-frequency rotor vibrations.",
    "Ground effect boosts lift close to the landing pad because rotor downwash compresses air below the blades.",
]

DRONE_TEMPLATES_VAL = [
    "Counter-rotating rotor pairs neutralize aerodynamic reaction torque so a multirotor holds heading steadily.",
    "Derivative damping inside the flight loop suppresses roll overshoot whenever gusts hit the quadcopter frame.",
    "Four ESC boards pull power from a 4S LiPo pack to modulate three-phase brushless rotor RPM smoothly.",
    "Barometer altitude estimates and optical flow velocity keep hovering survey aircraft level indoors.",
    "Reducing propeller pitch while widening rotor diameter stretches multirotor endurance in calm winds.",
    "Ground control software logs GPS coordinates, yaw heading, and cell voltage received over MAVLink telemetry.",
    "Stiff carbon arms keep motor harmonics away from the IMU gyroscope bandwidth during agile turns.",
    "Complementary filtering corrects slow gyro drift using steady downward acceleration readings in level hover.",
    "Higher rear thrust paired with reduced front thrust tilts the rotor plane forward to accelerate horizontally.",
    "Automatic return-to-home navigation engages if the radio receiver loses control frames beyond the timeout window.",
    "Air cushion compression near the runway lowers hover power draw through aerodynamic ground effect.",
    "Matching brushless KV ratings to battery cell count prevents motor overheating under sustained vertical climbs.",
]

CULINARY_TEMPLATES_TRAIN = [
    "The Maillard reaction browns amino acids and reducing sugars above 140 degrees Celsius for savory roasted depth.",
    "Egg yolk lecithin acts as an emulsifier that binds olive oil and lemon juice into smooth mayonnaise.",
    "Baker's yeast ferments flour sugars into carbon dioxide gas bubbles that leaven bread dough before baking.",
    "A classic French roux cooks equal parts butter and wheat flour to thicken soups and veloute sauces.",
    "Dry brining poultry with kosher salt seasons deep muscle fibers and dries the skin for crisp roasting.",
    "Tempering dark chocolate aligns cocoa butter crystals so the cooled shell snaps cleanly with glossy shine.",
    "Blooming ground spices in warm oil unlocks fat-soluble aromatic compounds across a simmering curry base.",
    "Resting seared steak lets internal moisture redistribute evenly before slicing across the muscle grain.",
    "Acidic buttermilk reacts with baking soda to create immediate lift in tender pancakes and quick biscuits.",
    "Slow braising melts tough collagen connective tissue into silky gelatin inside simmering winter stews.",
    "Blanching green beans in salted boiling water then shocking in ice water preserves bright chlorophyll color.",
    "Caramelizing onions slowly over low heat transforms sharp sulfur notes into sweet amber jam.",
]

CULINARY_TEMPLATES_VAL = [
    "High-heat searing triggers Maillard browning on roast surfaces and leaves flavorful pan fond for gravy.",
    "Whisking mustard and vinegar with olive oil forms a stable emulsion for bright salad vinaigrette.",
    "Active yeast colonies release carbon dioxide pockets that expand wet gluten networks inside a hot oven.",
    "Low moist heat breaks chewy collagen strands into rich gelatin throughout braised beef dishes.",
    "Careful cocoa butter tempering yields glossy chocolate bars with a crisp snap at room temperature.",
    "Plunging blanched broccoli into ice water halts carryover cooking and keeps every floret crunchy.",
    "Cooking wheat flour gently in melted butter removes raw starch taste before ladling warm stock for sauce.",
    "Salting chicken skin overnight draws out surface moisture so high oven heat crisps it evenly.",
    "Toasting cumin seeds in warm ghee releases fragrant volatile oils before simmering lentils.",
    "Slicing roasted flank steak perpendicular to long muscle fibers produces tender easy-to-chew strips.",
    "Slowly sweating sliced shallots over gentle heat develops deep sweetness without bitter scorching.",
    "Combining sour yogurt with baking soda generates rapid bubbles that lighten tender flatbread batters.",
]

ASTRONOMY_TEMPLATES_TRAIN = [
    "Kepler's third law links a planet's orbital period squared to the cube of its semi-major axis around the Sun.",
    "The transit method detects exoplanets by measuring tiny periodic dips in a host star's brightness.",
    "Lagrange points are five orbital locations where gravitational pulls of two bodies balance centrifugal force.",
    "Main-sequence stars fuse hydrogen nuclei into helium inside dense cores to balance gravitational collapse.",
    "Perihelion marks the closest point in an elliptical orbit to the Sun where orbital speed reaches its peak.",
    "Radial velocity spectroscopy tracks tiny Doppler shifts caused by an orbiting planet tugging its star.",
    "Neutron stars form when massive supergiant cores collapse until electrons and protons merge into neutrons.",
    "Cosmic redshift stretches light wavelengths from distant galaxies as spacetime expands across billions of years.",
    "Escape velocity depends on a planet's mass and radius rather than the mass of the departing spacecraft.",
    "Tidal locking synchronizes the Moon's axial rotation period with its orbital period around Earth.",
    "Globular clusters hold hundreds of thousands of ancient low-metallicity stars bound tightly by gravity.",
    "Infrared space telescopes peer through dense interstellar dust clouds to observe newborn protostars.",
]

ASTRONOMY_TEMPLATES_VAL = [
    "Exoplanet transit photometry records slight repeating starlight dips whenever a world crosses its star.",
    "Comets accelerate fastest near perihelion because solar gravity pulls hardest at closest approach.",
    "Observatories stationed near the L2 Lagrange point keep a cold stable view of faint deep-sky targets.",
    "Core hydrogen fusion supplies outward radiation pressure throughout a star's long main-sequence lifetime.",
    "Periodic Doppler wobble in stellar absorption lines reveals an unseen exoplanet's orbital period.",
    "Long infrared wavelengths pass smoothly through dusty nebulae to reveal young forming stellar disks.",
    "Earth's gravitational tidal torques locked the lunar rotation so one hemisphere always faces our planet.",
    "Expanding space stretches distant galaxy photons toward redder wavelengths proportional to cosmic distance.",
    "Supernova core collapse squeezes stellar remnants into city-sized neutron stars of extreme density.",
    "Planetary escape speed scales with the square root of mass divided by radius independent of rocket weight.",
    "Ancient spherical star clusters orbiting the galactic halo contain metal-poor stars born early in history.",
    "Outer planets take far longer to circle the Sun because orbital period grows rapidly with semi-major axis.",
]

# Completely disjoint fallback story pools (NEVER mixed across train/val!)
FALLBACK_STORIES_TRAIN = [
    "Once upon a time, a little dog named Milo found a bright red ball in the garden. He ran across the soft green grass and rolled the ball to his friend Lily. Lily laughed and threw the ball gently by the oak tree. Milo wagged his tail and brought it right back.",
    "Maya loved watching rain tap softly on her bedroom window. She picked up her yellow notebook and drew a small blue boat sailing across a quiet lake. When the clouds parted, a bright rainbow arched above the hills behind her house.",
    "Every morning, Leo helped his grandfather water the tomato plants in the backyard. They checked every green leaf for tiny ladybugs and picked two ripe tomatoes for lunch. Grandfather smiled and thanked Leo for being such a careful helper.",
    "A curious gray kitten climbed onto the sunny windowsill to watch birds hop along the fence. The kitten blinked slowly, curled into a warm ball, and fell asleep while the afternoon breeze rustled the curtains.",
    "Sam built a tall tower out of wooden blocks in the living room. When his little sister bumped the table, three blocks tumbled onto the rug. Sam smiled, handed her two blocks, and they rebuilt an even stronger bridge together.",
    "Nora packed two crisp apples and a checkered blanket for a picnic beside the creek. She listened to smooth water rush over shiny pebbles while dragonflies hovered near the tall reeds.",
    "Before sunrise, the village baker slid warm trays of cinnamon rolls into the brick oven. Soon a sweet scent drifted down the cobblestone lane and woke every sleepy neighbor with a smile.",
    "Owen painted a cardboard box silver and pretended it was a sturdy submarine exploring coral reefs. His stuffed bear sat beside the paper periscope watching imaginary sea turtles glide past.",
    "During autumn, Priya collected golden maple leaves along the park trail and pressed them flat inside a heavy dictionary. By winter she had an album full of crisp colorful shapes.",
    "A tiny brown sparrow discovered crumbs left near the park bench and chirped loudly to call its friends. Soon five sparrows hopped in neat circles sharing the afternoon snack.",
    "Lucas learned to tie his bright green shoelaces all by himself before school. He walked proudly down the front steps and showed his mother the tidy double bow.",
    "On Saturday evening, Hannah and her father set up a canvas tent under the backyard pine tree. They told funny stories by flashlight until crickets sang them gently to sleep.",
]

FALLBACK_STORIES_VAL = [
    "Clara spotted a painted turtle sunning itself on a mossy log at the edge of the quiet pond. She stood very still so the turtle stayed warm and relaxed in the morning light.",
    "When snow dusted the porch steps, Ethan pulled on wool mittens and rolled three neat snowballs into a cheerful snowman with a carrot nose and two twig arms.",
    "Tessa carried a watering can to the balcony pots and noticed her first purple flower bud opening toward the sun. She clapped softly and sketched the petals on her notepad.",
    "After dinner, Marco washed the ceramic soup bowls while his grandmother dried each one with a striped linen towel. Together they stacked every clean dish neatly inside the cupboard.",
    "A gentle breeze lifted Devon's diamond kite high above the soccer field. He unspooled extra string slowly and watched the bright orange tail dance against puffy white clouds.",
    "Inside the cozy library corner, Zara opened a picture book about mountain goats climbing steep rocky ledges. She traced the winding paths with her finger until closing time.",
]

# Structured 2-token nonce entities (space-separated root + tag):
# Because ByteLevel BPE splits on whitespace and cannot merge across spaces, EVERY train AND val
# entity has the EXACT same 2-token structure, EVERY constituent root & tag is seen hundreds of times
# in training (0 unseen tokens in val!), while the 2-token entity identities are strictly disjoint!
NONCE_ROOTS = [
    "bex", "caz", "dov", "fip", "gom", "hav", "jex", "kiv",
    "lum", "mep", "nov", "pax", "ruv", "sem", "tav", "zop",
]
NONCE_TAGS = [
    "ar", "el", "in", "or", "um", "an", "et", "il",
    "on", "us", "al", "en", "ir", "ot", "ul", "as",
]


def _build_disjoint_nonce_pools() -> Tuple[List[str], List[str]]:
    """Deterministically partition 256 (root, tag) pairs 80/20 with every root & tag in both splits."""
    rng = random.Random(2026)
    train_pool: List[str] = []
    val_pool: List[str] = []
    for r in NONCE_ROOTS:
        tags_shuf = list(NONCE_TAGS)
        rng.shuffle(tags_shuf)
        # 13 tags per root in train, 3 tags per root in val -> every root & tag thoroughly trained
        for t in tags_shuf[:13]:
            train_pool.append(f"{r} {t}")
        for t in tags_shuf[13:]:
            val_pool.append(f"{r} {t}")
    assert set(train_pool).isdisjoint(set(val_pool))
    return train_pool, val_pool


NONCE_POOL_TRAIN, NONCE_POOL_VAL = _build_disjoint_nonce_pools()


def _build_balanced_arithmetic_splits() -> Dict[str, Dict[str, List[Tuple[int, int, int]]]]:
    """Enumerate all unique canonical pairs from the full Cartesian product and split 80/20
    stratified by answer modulo 5 (ensuring ample unique validation pairs for +, -, and *).
    """
    rng = random.Random(1337)
    splits: Dict[str, Dict[str, List[Tuple[int, int, int]]]] = {
        "+": {"train": [], "val": []},
        "-": {"train": [], "val": []},
        "*": {"train": [], "val": []},
    }

    # Build deduplicated canonical pairs over the FULL Cartesian products (preserving 21..25!)
    add_pairs = sorted({(min(a, b), max(a, b)) for a in range(1, 26) for b in range(1, 21)})
    mul_pairs = sorted({(min(a, b), max(a, b)) for a in range(2, 13) for b in range(2, 13)})
    sub_pairs = sorted({(a, b) for a in range(1, 26) for b in range(1, 21) if b <= a})

    op_specs = [
        ("+", [(a, b, a + b) for a, b in add_pairs]),
        ("*", [(a, b, a * b) for a, b in mul_pairs]),
        ("-", [(a, b, a - b) for a, b in sub_pairs]),
    ]

    for op, all_items in op_specs:
        # Stratify by ans % 5 so every residue class is balanced AND multiplication gets >=12 unique val pairs
        strata: Dict[int, List[Tuple[int, int, int]]] = {}
        for item in all_items:
            strata.setdefault(item[2] % 5, []).append(item)
        for mod_key in sorted(strata.keys()):
            bucket = list(strata[mod_key])
            rng.shuffle(bucket)
            n_val = max(1, int(round(len(bucket) * 0.2)))
            splits[op]["val"].extend(bucket[:n_val])
            splits[op]["train"].extend(bucket[n_val:])

    # Assert strict canonical-pair disjointness and healthy unique validation sizes
    for op in ("+", "-", "*"):
        tr_keys = {(a, b) for a, b, _ in splits[op]["train"]}
        va_keys = {(a, b) for a, b, _ in splits[op]["val"]}
        assert tr_keys.isdisjoint(va_keys), f"Arithmetic canonical overlap for {op}!"
        assert len(va_keys) >= 12, f"Too few unique val pairs for {op}: {len(va_keys)}"
    return splits


_ARITHMETIC_SPLITS = _build_balanced_arithmetic_splits()


def arithmetic_split_summary() -> Dict[str, Dict[str, int]]:
    return {
        op: {"train_unique_pairs": len(v["train"]), "val_unique_pairs": len(v["val"])}
        for op, v in _ARITHMETIC_SPLITS.items()
    }


def generate_tier1_alphabet_examples(rng: random.Random, n: int, split: str) -> List[Tuple[str, str]]:
    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    out: List[Tuple[str, str]] = []
    for _ in range(n):
        if rng.random() < 0.5:
            valid_starts = [i for i in range(0, 21) if (i % 4 == 0) == (split == "val")]
            start = rng.choice(valid_starts)
            seq = " ".join(letters[start : start + 4])
            ans = letters[start + 4]
            out.append((f"Alphabet sequence: {seq} ->", ans))
        else:
            step = rng.choice([1, 2, 3])
            valid_bases = [b for b in range(1, 30) if (b % 5 == 0) == (split == "val")]
            base = rng.choice(valid_bases)
            seq = " ".join(str(base + step * i) for i in range(4))
            ans = str(base + step * 4)
            out.append((f"Count by {step}: {seq} ->", ans))
    return out


def generate_tier2_arithmetic_examples(rng: random.Random, n: int, split: str) -> List[Tuple[str, str]]:
    """Tier 2: Basic arithmetic from answer-stratified, commutative-canonicalized disjoint splits.

    For `split == 'val'`, emits each unique held-out canonical pair AT MOST ONCE (no duplicate
    resampling masquerading as independent samples), balanced evenly across +, -, and *.
    """
    out: List[Tuple[str, str]] = []
    if split == "val":
        per_op_cap = max(1, n // 3)
        for op in ("+", "-", "*"):
            pool = list(_ARITHMETIC_SPLITS[op]["val"])
            rng.shuffle(pool)
            for a, b, ans in pool[:per_op_cap]:
                if op in ("+", "*") and rng.random() < 0.5:
                    a, b = b, a
                out.append((f"Math: {a} {op} {b} =", str(ans)))
        rng.shuffle(out)
        return out

    for _ in range(n):
        op = rng.choice(["+", "-", "*"])
        a, b, ans = rng.choice(_ARITHMETIC_SPLITS[op][split])
        if op in ("+", "*") and rng.random() < 0.5:
            a, b = b, a
        out.append((f"Math: {a} {op} {b} =", str(ans)))
    return out


def generate_tier3_fact_examples(rng: random.Random, n: int, split: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    prefixes = ["Answer:", "Check fact:"] if split == "val" else ["Fact:", "Recall:", "Knowledge:"]
    for _ in range(n):
        q, a = rng.choice(WORLD_FACTS)
        out.append((f"{rng.choice(prefixes)} {q}", a))
    return out


def generate_tier4_logic_examples(rng: random.Random, n: int, split: str) -> List[Tuple[str, str]]:
    pool = NONCE_POOL_VAL if split == "val" else NONCE_POOL_TRAIN
    relations = [
        ("heavier", "Heaviest", "Lightest"),
        ("taller", "Tallest", "Shortest"),
        ("faster", "Fastest", "Slowest"),
        ("older", "Oldest", "Youngest"),
    ]
    out: List[Tuple[str, str]] = []
    for _ in range(n):
        if rng.random() < 0.6:
            a, b, c = rng.sample(pool, 3)
            rel, hi_lbl, lo_lbl = rng.choice(relations)
            s1, s2 = f"{a} is {rel} than {b}.", f"{b} is {rel} than {c}."
            stmts = f"{s1} {s2}" if rng.random() < 0.5 else f"{s2} {s1}"
            if rng.random() < 0.5:
                out.append((f"Logic: {stmts} {hi_lbl}:", a))
            else:
                out.append((f"Logic: {stmts} {lo_lbl}:", c))
        else:
            x_val, y_val, z_val = rng.sample(pool, 3)
            pairs = [("alpha", x_val), ("beta", y_val), ("gamma", z_val)]
            rng.shuffle(pairs)
            assign_str = ", ".join(f"{k} = {v}" for k, v in pairs)
            q_key, q_val = rng.choice(pairs)
            out.append((f"Rule: {assign_str}. Query {q_key} ->", q_val))
    return out


def load_tinystories_texts(max_stories: int = 6000, seed: int = 42) -> Tuple[List[str], List[str], bool]:
    """Load TinyStories (deduplicated before splitting) with disjoint fallback pools if offline.

    Returns (train_stories, val_stories, is_fallback).
    """
    rng = random.Random(seed)
    try:
        from datasets import load_dataset

        ds = load_dataset("roneneldan/TinyStories", split=f"train[:{max_stories}]")
        # Deduplicate unique stories before splitting to guarantee disjointness
        unique_texts = list(
            dict.fromkeys(
                row["text"].strip()
                for row in ds
                if row.get("text") and len(row["text"].strip()) > 40
            )
        )
        rng.shuffle(unique_texts)
        split_idx = int(len(unique_texts) * 0.92)
        train_s = unique_texts[:split_idx]
        val_s = unique_texts[split_idx:]
        assert set(train_s).isdisjoint(set(val_s)), "Train/val story overlap detected!"
        return train_s, val_s, False
    except Exception as exc:
        print(
            f"[datasets] WARNING: TinyStories download unavailable ({exc}); "
            "using disjoint built-in fallback story pools (marked is_fallback=True)."
        )
        assert set(FALLBACK_STORIES_TRAIN).isdisjoint(set(FALLBACK_STORIES_VAL))
        train_s = [FALLBACK_STORIES_TRAIN[i % len(FALLBACK_STORIES_TRAIN)] for i in range(480)]
        val_s = list(FALLBACK_STORIES_VAL)
        rng.shuffle(train_s)
        assert set(train_s).isdisjoint(set(val_s)), "Fallback train/val overlap detected!"
        return train_s, val_s, True


def build_bpe_tokenizer(texts: List[str], vocab_size: int = 4096, save_path: Path | None = None):
    """Train a strictly train-only ByteLevel BPE tokenizer (handles unseen ASCII strings without <unk>)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(save_path))
    return tok


def tokenizer_fingerprint(tokenizer) -> str:
    return hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest()[:16]


def eval_bundle_fingerprint(bundle: Dict[str, object]) -> str:
    """Deterministic SHA-256 fingerprint over evaluation & calibration splits + fallback flag."""
    payload = {
        "cache_tag": bundle.get("cache_tag"),
        "is_fallback": bundle.get("is_fallback"),
        "tokenizer_sha256": bundle.get("tokenizer_sha256"),
        "val_general_texts": bundle.get("val_general_texts"),
        "val_domain_drone": bundle.get("val_domain_drone"),
        "val_domain_culinary": bundle.get("val_domain_culinary"),
        "val_domain_astronomy": bundle.get("val_domain_astronomy"),
        "calib_domain_drone": bundle.get("calib_domain_drone"),
        "calib_domain_other": bundle.get("calib_domain_other"),
        "probes_val": bundle.get("probes_val"),
    }
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class PackedLMDataset(Dataset):
    """Packs tokenized documents into fixed-length causal LM blocks (x, y)."""

    def __init__(self, token_ids: List[int], seq_len: int):
        self.seq_len = seq_len
        n_blocks = max(1, (len(token_ids) - 1) // seq_len)
        usable = n_blocks * seq_len + 1
        if len(token_ids) < usable:
            token_ids = token_ids + [0] * (usable - len(token_ids))
        self.data = torch.tensor(token_ids[:usable], dtype=torch.long)
        self.n_blocks = n_blocks

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len + 1]
        return chunk[:-1], chunk[1:]


def encode_corpus(tokenizer, texts: List[str]) -> List[int]:
    eos_id = tokenizer.token_to_id("<eos>") or 3
    ids: List[int] = []
    for txt in texts:
        ids.extend(tokenizer.encode(txt).ids)
        ids.append(eos_id)
    return ids


def prepare_experiment_corpus(
    cache_dir: Path,
    vocab_size: int = 4096,
    max_stories: int = 6000,
    seed: int = 42,
    allow_fallback: bool = True,
) -> Dict[str, object]:
    """Build or load the versioned Experiment 2 & 3 corpus, tokenizer, and held-out probes.

    Cache keys include (generator_version, seed, max_stories, vocab_size). Offline fallback
    corpora are NEVER saved to the online cache key so returning online always fetches real data.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_tag = f"{CORPUS_GENERATOR_VERSION}_s{seed}_m{max_stories}_v{vocab_size}"
    tok_path = cache_dir / f"bpe_{cache_tag}.json"
    meta_path = cache_dir / f"bundle_{cache_tag}.json"

    if tok_path.exists() and meta_path.exists():
        from tokenizers import Tokenizer

        with open(meta_path, "r", encoding="utf-8") as f:
            bundle = json.load(f)
        if not bundle.get("is_fallback", False):
            tok = Tokenizer.from_file(str(tok_path))
            bundle["tokenizer"] = tok
            bundle["tokenizer_sha256"] = tokenizer_fingerprint(tok)
            bundle["bundle_sha256"] = eval_bundle_fingerprint(bundle)
            return bundle

    rng = random.Random(seed)
    stories_train, stories_val, is_fallback = load_tinystories_texts(max_stories=max_stories, seed=seed)
    if is_fallback and not allow_fallback:
        raise RuntimeError("TinyStories unavailable and allow_fallback=False.")

    t1_train = generate_tier1_alphabet_examples(rng, 1200, "train")
    t1_val = generate_tier1_alphabet_examples(rng, 120, "val")

    t2_train = generate_tier2_arithmetic_examples(rng, 1200, "train")
    t2_val = generate_tier2_arithmetic_examples(rng, 120, "val")

    t3_train = generate_tier3_fact_examples(rng, 900, "train")
    t3_val = generate_tier3_fact_examples(rng, 120, "val")

    t4_train = generate_tier4_logic_examples(rng, 1800, "train")
    t4_val = generate_tier4_logic_examples(rng, 150, "val")

    def pack_pairs(pairs: List[Tuple[str, str]]) -> List[str]:
        return [f"{p} {a}." for p, a in pairs]

    drone_train = DRONE_TEMPLATES_TRAIN * 45
    culinary_train = CULINARY_TEMPLATES_TRAIN * 45
    astronomy_train = ASTRONOMY_TEMPLATES_TRAIN * 45

    # Assert domain train/val strict disjointness
    assert set(DRONE_TEMPLATES_TRAIN).isdisjoint(set(DRONE_TEMPLATES_VAL))
    assert set(CULINARY_TEMPLATES_TRAIN).isdisjoint(set(CULINARY_TEMPLATES_VAL))
    assert set(ASTRONOMY_TEMPLATES_TRAIN).isdisjoint(set(ASTRONOMY_TEMPLATES_VAL))

    train_texts = (
        stories_train
        + pack_pairs(t1_train)
        + pack_pairs(t2_train)
        + pack_pairs(t3_train)
        + pack_pairs(t4_train)
        + drone_train
        + culinary_train
        + astronomy_train
    )
    rng.shuffle(train_texts)

    # Train BPE STRICTLY on train_texts (zero validation nonce leakage!)
    save_tok_target = None if is_fallback else tok_path
    tok = build_bpe_tokenizer(train_texts, vocab_size=vocab_size, save_path=save_tok_target)
    tok_sha = tokenizer_fingerprint(tok)

    bundle = {
        "cache_tag": cache_tag,
        "generator_version": CORPUS_GENERATOR_VERSION,
        "seed": seed,
        "max_stories": max_stories,
        "vocab_size": vocab_size,
        "is_fallback": is_fallback,
        "arithmetic_split_counts": arithmetic_split_summary(),
        "tokenizer_sha256": tok_sha,
        "train_texts": train_texts,
        "val_general_texts": stories_val[:300],
        "val_domain_drone": list(DRONE_TEMPLATES_VAL),
        "val_domain_culinary": list(CULINARY_TEMPLATES_VAL),
        "val_domain_astronomy": list(ASTRONOMY_TEMPLATES_VAL),
        "calib_domain_drone": list(DRONE_TEMPLATES_TRAIN),
        "calib_domain_other": list(stories_train[:40]) + list(CULINARY_TEMPLATES_TRAIN) + list(ASTRONOMY_TEMPLATES_TRAIN),
        "calib_domain_control": list(CULINARY_TEMPLATES_TRAIN) + list(ASTRONOMY_TEMPLATES_TRAIN),
        "probes_val": {
            "tier1_alphabets": t1_val,
            "tier2_arithmetic": t2_val,
            "tier3_facts": t3_val,
            "tier4_fact_free_logic": t4_val,
        },
        "probes_calib": {
            "tier1_alphabets": t1_train[:30],
            "tier2_arithmetic": t2_train[:30],
            "tier3_facts": t3_train[:30],
            "tier4_fact_free_logic": t4_train[:30],
        },
    }

    bundle["bundle_sha256"] = eval_bundle_fingerprint(bundle)

    if not is_fallback:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, allow_nan=False)

    bundle["tokenizer"] = tok
    return bundle
