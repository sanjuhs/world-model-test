# A second reading curriculum

The four new waves contain **40,000,366 training targets** in **430,588 records**. The same 4,096-token vocabulary is used throughout. Combined with the first 10,001,748 training targets, one pass over both corpora gives **50,002,114**. The counts include one end marker per record. Replayed tokens and overlapping input context are excluded.

## Learning progression

A wave covers about ten million targets. Each includes all seven sources, along with all four difficulty levels. Within each source we ordered examples by difficulty, gave 40% of the groups a random rank, divided the resulting stream into four waves by target count, then shuffled within each wave. The difficulty labels describe the curriculum. They are not estimates of a child’s developmental age.

| Wave | Examples | Targets | Introductory | Intermediate | Linked facts | Advanced |
|---|---:|---:|---:|---:|---:|---:|
| [1](data/train_1.jsonl) | 127,685 | 10,000,536 | 42.8% | 32.0% | 11.2% | 14.0% |
| [2](data/train_2.jsonl) | 110,784 | 9,999,866 | 6.2% | 37.5% | 42.5% | 13.8% |
| [3](data/train_3.jsonl) | 100,659 | 10,000,695 | 6.1% | 8.8% | 47.7% | 37.4% |
| [4](data/train_4.jsonl) | 91,460 | 9,999,269 | 5.9% | 8.8% | 11.6% | 73.8% |

## Where the text comes from

The story, dialogue and creative streams contain complete, separate [TinyStories V2 GPT-4 documents](https://huggingface.co/datasets/roneneldan/TinyStories) from pinned source ranges. They are synthetic prose. Dialogue selection requires evidence of multiple speakers. Creative selection uses simile or fantasy cues. The other sources use code and hand-authored examples. Each paired comprehension and social scene has counterfactual variants. No model-generated planning text was added.

| Source | Examples | Targets |
|---|---:|---:|
| stories | 93,934 | 16,000,008 |
| dialogue | 40,936 | 8,000,070 |
| creative | 9,961 | 2,000,005 |
| grounded | 97,135 | 4,000,023 |
| math | 74,682 | 3,000,028 |
| social | 46,594 | 3,000,174 |
| comprehension | 67,346 | 4,000,058 |

## Context length

Of 144,831 selected story documents, 7.7% fit in 128 tokens and 94.5% fit in 256. The selection caps documents at 512. Shorter windows score every target once using overlap. Only the earlier context is lost. See the [pre-cap distribution](sources/stories.audit.json) for selection effects.

## Quality checks

The new validation set contains 218,669 targets. A further 211,793 are reserved for a later test. The packer keeps families together by source, rejects repeated normalized full texts across both versions and checks every target against its original tokenizer encoding. It also reconstructs the target stream from the overlapping 128-token windows. This allows related plots and shared wording. Human review of every record has not occurred.

[Manifest and hashes](data/manifest.json) · [Source verification](sources/stories.verified.json) · [Packing and verification](../curriculum/v2_pack.py)

## Exact examples from the training set

The first record of each source in wave one is reproduced below.

### Stories · 48cb3d8a444ff600d78e0b4c

> Once upon a time, there was a cheerful little car named Zoom. Zoom loved to go fast and play with his friends. One day, Zoom went for a drive in the park. As Zoom was driving, he saw a big cup of cocoa on a table. Zoom was curious and wanted to know what it was. He drove closer and saw that it was a yummy treat. Zoom wanted to share the cocoa with his friends. Zoom invited his friends to the park. They all came and saw the big cup of cocoa. They were so happy and excited. They all took turns drinking the cocoa and playing together. Zoom was the happiest car in the park.

### Dialogue · e4c7c9f507b97452f2a0243c

> Once upon a time, there was a cat named Tom. Tom loved to play with balls of yarn. One day, he found a big ball of fancy yarn. It was very pretty, and it sparkled in the sun. Tom played with the fancy yarn all day. He rolled it, and chased it, and jumped on it. Then, his friend Sue came over. Sue saw the fancy yarn and said, "Wow, that's a pretty yarn! Can I play with it too?" Tom didn't want to share, so he said, "No, it's mine!" Sue felt sad and left. Later, Tom went to look for his fancy yarn, but it was gone! It had vanished! Tom looked everywhere, but he could not find it. He felt very sad and lonely. Then, Tom saw Sue playing with a ball of yarn. He went over to her and said, "I'm sorry I didn't share my fancy yarn with you. Can I play with your yarn?" Sue smiled and said, "Of course!" They played together and had lots of fun. The moral of the story is that sharing is important. When we share, we can have fun with our friends and not feel lonely.

### Creative · a3f8abf1c197a594d443ea81

> One day, a chubby cat named Mimi found a magic cube. Mimi loved to play with the cube. She would roll it, toss it, and even sleep with it. The cube was her best friend. One sunny day, Mimi met a little bird with a hurt wing. The bird could not fly. Mimi felt sad for the bird. She wanted to help the bird heal. Mimi had an idea. She said, "Maybe my magic cube can help you." Mimi took the cube to the bird. She asked the cube to help the bird heal. The cube began to glow. Suddenly, the bird's wing was all better! But something unexpected happened. The bird turned into a big, friendly dog! Mimi was surprised, but they became best friends and played together all day long.

### Grounded · grounded-bd83ebd949d2acfce95030d6

> I see a shell on the egg. The sandwich has a filling. Which one has a filling? The sandwich.

### Math · math-c557fd769278d6183f9463bd

> A solid rectangular stack is 5 cubes wide, 4 deep and 11 high. One layer contains 20 cubes. Multiplying by 11 gives 220 cubes in all.

### Social · soc-b5bfb4ce3f8652fdce154121

> One windy day, Omar and Arlo sat under a tree. "May I have cherries?" Arlo asked. Omar said, "I would like peaches." A bell rang in the distance.
> Q: Who asked for cherries?
> A: Arlo.

### Comprehension · cmp-08f94e926c8a91de23e656c2

> The children made plans. Joy wanted to write a play. Arlo was eager to play a tune.
> Q: Who wanted to write a play?
> A: Joy.

### One full belief and intention family

The four passages have identical word counts. Tracking whose belief is stated changes the label. These are controlled examples with explicitly supplied facts.

> The yellow bin holds the spoon. The blue bin holds the ribbon. We do not know what Eva thinks. Joe thinks the ribbon is in the blue bin. Emma thinks the ribbon is in the yellow bin. Eva tells Arlo, "The ribbon is in the yellow bin." Eva wants Arlo to believe it.
> Q: Was the statement the truth, a mistake, a lie, or unknown?
> A: unknown.

> The yellow bin holds the ribbon. The blue bin holds the spoon. We do not know what Joe thinks. Emma thinks the ribbon is in the blue bin. Eva thinks the ribbon is in the yellow bin. Eva tells Arlo, "The ribbon is in the yellow bin." Eva wants Arlo to believe it.
> Q: Was the statement the truth, a mistake, a lie, or unknown?
> A: truth.

> The yellow bin holds the spoon. The blue bin holds the ribbon. We do not know what Emma thinks. Eva thinks the ribbon is in the blue bin. Joe thinks the ribbon is in the yellow bin. Eva tells Arlo, "The ribbon is in the yellow bin." Eva wants Arlo to believe it.
> Q: Was the statement the truth, a mistake, a lie, or unknown?
> A: lie.

> The yellow bin holds the spoon. The blue bin holds the ribbon. We do not know what Joe thinks. Emma thinks the ribbon is in the blue bin. Eva thinks the ribbon is in the yellow bin. Eva tells Arlo, "The ribbon is in the yellow bin." Eva wants Arlo to believe it.
> Q: Was the statement the truth, a mistake, a lie, or unknown?
> A: mistake.
