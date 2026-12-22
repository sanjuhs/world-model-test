"""A small world of objects. Keep truth in editable tables and vary the language."""
import csv
from functools import lru_cache
from pathlib import Path
from .pairs import NAMES

@lru_cache(maxsize=1)
def inventory():
    rows = []
    for file in ('objects_home.tsv','objects_world.tsv'):
        with Path(__file__).with_name(file).open(encoding='utf-8') as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                assert set(row)==set('noun kind part use place change result related'.split())
                assert all(v and v.strip()==v and v[-1] not in '.!?' for v in row.values()), row
                rows.append(row)
    assert len(rows)==len({r['noun'] for r in rows})==100
    return rows


def generate(rng, stage, split, *, focus=None, facet=None):
    rows=inventory()
    a,b=rng.sample(NAMES[split],2)
    i=('train','val','test').index(split)
    row=focus or rng.choice(rows)
    other=rng.choice(rows)
    while other['kind']==row['kind'] or other['use']==row['use'] or other['part']==row['part']:
        other=rng.choice(rows)
    x,y=row['noun'],other['noun']
    order=rng.randrange(2)
    left,right=(x,y) if order==0 else (y,x)
    part,use,place=row['part'],row['use'],row['place']
    task=facet or rng.choice({
        1:('kind','part','use','place'),
        2:('find_use','part','link','owner_use'),
        3:('effect','cause','owner_use','link'),
        4:('effect','cause','transfer','perspective_use')}[stage])
    # Split-specific wordings, shared knowledge. Only the facts in the text
    # are inputs. The structured metadata never goes into a language-model batch.
    ctx=[f'{a} points to the {x} {place}.',f'{a} sees the {x} {place}.',
         f'{a} notices the {x} {place}.'][i]
    if split=='train' and task in ('kind','part','use','place','cause','effect','link'):
        ctx=rng.choice([ctx, f'{a} points to the {x} {place} and smiles.',
                        f'{a} points to the {x} {place} and nods.',
                        f'{a} points to the {x} {place}. {b} looks too.'])
    facts={'noun':x,'contrast':y,'person':a,'friend':b,'order':order,'facet':task}
    if task=='kind':
        ctx+=f' The {x} is {row["kind"]}.'
        q=[f'What kind of thing is the {x}?',f'What is the {x} called here?',
           f'Which category describes the {x}?'][i]
        ans=row['kind']
    elif task=='part':
        ctx+=f' The {x} has {part}.'
        q=[f'What does the {x} have?',f'What feature of the {x} did we learn about?',
           f'Which detail about the {x} was mentioned?'][i]
        ans=part
    elif task=='use':
        ctx+=f' {a} says, "I use the {x} to {use}."'
        q=[f'What does {a} use the {x} to do?',f'What can {a} do with the {x}?',
           f'What job does the {x} help {a} do?'][i]
        ans=use.replace('my ', 'their ')
    elif task=='place':
        ctx+=f' {b} looks for the {x}.'
        q=[f'Where is the {x}?',f'Where should {b} look?',f'Where did {a} see the {x}?'][i]
        ans=place
    elif task=='link':
        ctx+=' '+row['related']+'.'
        q=[f'Who points to the {x}?',f'Who sees the {x}?',f'Who notices the {x}?'][i]
        ans=a
    elif task=='find_use':
        ctx=f'{a} is playing a guessing game. The two picture cards show the {left} and the {right}.'
        clues=[f"The {x} card says, 'I use this to {use}.'",
               f"The {y} card says, 'I use this to {other['use']}.'"]
        rng.shuffle(clues)
        ctx+=' '+' '.join(clues)
        q=[f'Which card shows how to {use}?',f'Which item would {a} pick to {use}?',
           f'What could {a} use to {use}?'][i]
        ans=x
    elif task in ('owner_use','transfer','perspective_use'):
        lines=[f'{a} has the picture of the {x}.',f'{b} has the picture of the {y}.']
        ctx=' '.join(lines[::1-2*order])
        if task=='perspective_use':
            ctx+=f' {a} tells {b}, "I can use the {x} to {use}."'
            q=['Who is "I" here?', 'Who is talking about their own action?',
               'Who spoke about using the object?'][i]
            ans=a
        else:
            clues=[f'The {x} picture shows how people can {use}.',f"The {y} picture shows how people can {other['use']}."]
            rng.shuffle(clues)
            ctx+=' '+' '.join(clues)
            if task=='transfer': ctx+=' The two children exchange pictures.'
            q=[f'Who now holds the picture of something used to {use}?',
               f'Who now has the picture of an item that helps someone {use}?',
               f'To find a picture of something you could use to {use}, who would you ask now?'][i]
            ans=b if task=='transfer' else a
    else:
        ctx+=f' {b} reads a card about the {x}. It says, "{row["change"]}.'
        if task=='cause':
            ctx+=f' {row["result"]}."'
            q=['What action caused this result?', 'Which action came first?',
               'What did the person do just before the change?'][i]
            ans=row['change']
        else:
            ctx+='"'
            q=['What is likely to happen next?', 'What might be the immediate result?',
               'What change would you expect?'][i]
            ans=row['result']
    if task in ('transfer','owner_use'):
        ctx=ctx.replace(' my ', ' their ')
    if task in ('owner_use','transfer','find_use'):
        q=q.replace(' my ', ' your ' if (task=='find_use' and i in (0,2)) or (task!='find_use' and i==2) else ' their ')
    return dict(context=ctx,question=q,answer=ans,facts=facts,template=f'{split}_object_{task}',
                task='object_'+task)
