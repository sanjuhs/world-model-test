"""Balanced development probes. One new wording per noun and facet."""
import json
import random
from tokenizers import Tokenizer
from . import build, objects, stories
from .verify import FACETS, check


def examples():
    rng = random.Random('object-exam-1')
    relations = {r['context']:r for r in build_exam_relations()}
    names = 'Joy Ken Rosa Liam Ravi Ali Eve Luca'.split()
    for obj in objects.inventory():
        x = obj['noun']
        a, b = rng.sample(names, 2)
        other = rng.choice([o for o in objects.inventory() if o['kind'] != obj['kind']
                            and o['use'] != obj['use']])
        y = other['noun']
        use, second = obj['use'], other['use']
        action = use.replace('my ', 'your ')
        rel = relations[obj['related']+'.']
        owners = [f'{a} holds the {x} card.', f'{b} holds the {y} card.']
        rng.shuffle(owners)
        cards = [f'The {x} card reads, "I can {use}."', f'The {y} card reads, "I can {second}."']
        rng.shuffle(cards)
        clues = ' '.join(cards)
        hands = ' '.join(owners) + ' ' + clues
        intro = f'I found the {x} {obj["place"]}.'
        labels = {
            'kind':(f'My notes say the {x} is {obj["kind"]}.', f'How do my notes classify the {x}?',obj['kind']),
            'part':(f'Look at the {x}. I noticed {obj["part"]}.',f'What did I notice about the {x}?',obj['part']),
            'place':(intro, f'Where did I find the {x}?', obj['place']),
            'use':(f'I picked the {x} so I could {use}.', f'What did I want to do with the {x}?', use),
            'find_use':(clues, f'According to the cards, which object helps you {action}?',x),
            'link':(intro+' '+rel['context'],rel['question'],rel['answer']),
            'owner_use':(hands, f'Who has the card that says "I can {use}"?',a),
            'transfer':(hands+' The children swap cards once.', f'Who ends up with the card that says "I can {use}"?',b),
            'perspective_use':(f'{b} asks about the {x}. "I can {use}," replies {a}.',
                               'Which person does "I" stand for?',a),
            'cause':(f'{obj["change"]}. {obj["result"]}.', 'Which action led to this change?', obj['change']),
            'effect':(f'{obj["change"]}.',f'What change might I see right after that?',obj['result'])
        }
        for facet in FACETS:
            ctx, q, answer = labels[facet]
            yield dict(noun=x,facet=facet,context=ctx,question=q,answer=answer,
                       mode='rubric' if facet == 'effect' else 'qa', split='object_diagnostic')


def build_exam_relations():
    from .exam import challenges
    return (r for r in challenges() if r['group'] == 'relation')


def main():
    tok = Tokenizer.from_file(str(build.DATA/'tokenizer.json'))
    seen = set()
    for path in [*sorted(build.DATA.glob('*.jsonl')), build.OUT/'diagnostics.jsonl']:
        with path.open() as stream:
            seen.update(json.loads(line)['id'] for line in stream)
    rows = []
    for r in examples():
        key = stories.fingerprint(r['context']+' '+r['question'])
        check(key not in seen, f'prompt collision for {r["noun"]} / {r["facet"]}')
        seen.add(key)
        prompt, suffix = build.render(r)
        check(len(tok.encode(prompt+suffix).ids)+1 <= 128, key)
        rows.append(build.serialize(dict(r, id=key, prompt=prompt)))
    check(len(rows)==1100,'incomplete grid')
    (build.OUT/'object_diagnostics.jsonl').write_text('\n'.join(rows)+'\n')
    print(len(rows), 'unique object probes outside the corpus and the story diagnostics')


if __name__ == '__main__':
    main()
