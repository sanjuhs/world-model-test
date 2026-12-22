"""Paired, executable social reading lessons for the second corpus. No test material."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
from .loader import DATA
from .social import _NAMES, _ITEMS, _FOODS, _COLORS

OUT=DATA.parents[1]/'corpus_v2'/'sources'
TIMES=('One rainy day','After school','Early one morning','Before lunch','On Saturday',
       'That afternoon','At noon','After the sun came out','Just before dinner','One windy day',
       'At the end of the day','On the first day of spring')
MOTIVES=(
 ('folded a paper boat','wanted to see it float','made a paper fan','wanted to cool down'),
 ('took a coat','felt cold','carried a lamp','needed more light'),
 ('put up a tent','wanted a place to sleep','lit a lantern','wanted to read after dark'),
 ('drew a map','wanted to remember the way home','wrote a letter','wanted to thank a friend'),
 ('borrowed a bucket','wanted to collect rainwater','brought a towel','wanted to dry a wet seat'),
 ('planted a seed','wanted to grow a flower','filled a bowl','wanted to give the dog some water'),
 ('pulled the curtains shut','wanted to block the bright light','opened a window','wanted fresh air'),
 ('saved a slice of cake','wanted to share it later','put away the dishes','needed space on the table'),
 ('packed an extra sandwich','expected a hungry friend','took a bigger bag','needed room for a book'),
 ('went to the library','wanted to borrow a story','went to the market','needed some fruit'),
 ('ran to the gate','wanted to catch the bus','waited by the door','wanted to greet a visitor'),
 ('tied a ribbon on the bag','wanted to spot it in a crowd','put a card in the bag','wanted to send a message'))
MOODS=(
 ('excited','a long trip was about to begin','nervous','the road was new'),
 ('sad','a friend had moved away','glad','a letter had arrived'),
 ('proud','the kite finally flew','worried','the string looked weak'),
 ('angry','someone tore the picture','relieved','the paint had washed off'),
 ('happy','the picnic could go ahead','disappointed','the game was over'),
 ('shy','there were so many new faces','curious','a strange sound came from the hall'),
 ('surprised','a tiny bird landed nearby','calm','the storm had passed'),
 ('grateful','a friend offered help','lonely','everyone else had gone home'))
FILLERS=('The clock ticked softly.','A robin sang outside.','A red dog ran past the window.',
         'The rain stopped.','A bell rang in the distance.','Somewhere a door creaked.',
         'The room was quiet for a moment.','A patch of sunlight crossed the floor.',
         'A fly buzzed past.','A breeze stirred the leaves outside.')
def key(s):
    return hashlib.sha256(s.encode()).hexdigest()[:24]
def bag(s):
    return sorted(re.findall(r"\w+",s.casefold()))

def scene(r,split,stage):
    a,b,c,d=r.sample(_NAMES[split],4)
    time=r.choice(TIMES)
    x,y=r.sample(_FOODS,2)
    item,foil=r.sample(_ITEMS,2)
    left,right=r.sample(_COLORS,2)
    box=r.choice(['box','basket','bag','bin'])
    target=r.choice([a,b])
    order=r.randrange(2)
    filler=r.choice(FILLERS) if r.random()<.6 else ''
    pairs=[]
    def add(lines,q,answer,facts):
        passage=' '.join(s for s in lines if s)
        prompt=passage+'\nQ: '+q+'\nA:'
        pairs.append((prompt,' '+answer+'.',facts))
    task=r.choice((('taste','speaker'),('motive','emotion'),('belief','reality'),('statement',))[stage-1])
    if stage==1:
        first=r.choice(['I would like','My favorite snacks are','I want','Please pass me','I like'])
        last=r.choice(['I will have','I choose','I would like','I prefer','I want'])
        place=r.choice(['at the table','on the lawn','in the kitchen','by the lake','under a tree'])
        intro=f'{time}, {a} and {b} sat {place}.'
        q=(r.choice([f'Who asked for {x}?',f'Who wanted {x}?']) if task=='speaker' else
           r.choice([f'What did {target} want?',f'Which food did {target} choose?']))
        if task=='speaker': first=r.choice(['Please pass me','May I have','Could I have'])
        for m,n in ((a,b),(b,a)):
            one=(f'"{first} {x}?" {m} asked.' if first.endswith('have') else
                 f'"{first} {x}," {m} said.')
            two=f'{n} said, "{last} {y}."'
            add([intro,*([one,two][::1-2*order]),filler],q,
                m if task=='speaker' else (x if target==m else y),dict(person=m,other=n,x=x,y=y,target=target))
    elif stage==2:
        u,v,w,z=r.choice(MOODS if task=='emotion' else MOTIVES)
        question=(f'How did {target} feel?' if task=='emotion'
                  else r.choice([f'Why did {target} do that?',f'What reason did {target} have?']))
        intro=f'{time}, {a} and {b} told {c} about their day.'
        for m,n in ((a,b),(b,a)):
            if task=='emotion':
                lines=[f'{m} felt {u} because {v}.',f'{n} felt {w} because {z}.']
                answer=u if target==m else w
            else:
                lines=[f'{m} {u} because {m} {v}.',f'{n} {w} because {n} {z}.']
                answer=target+' '+(v if target==m else z)
            add([intro,*lines[::1-2*order],filler],question,answer,
                dict(person=m,other=n,a=u,b=w,why=v,other_why=z,target=target))
    elif stage==3:
        x,y=f'{left} {box}',f'{right} {box}'
        intro=f'{time}, {a} and {b} saw the {item} in the {{start}}.'
        away=r.choice(['went out to play','left to get a drink','went outside','left the room'])
        q=(r.choice([f'Where does {target} think the {item} is?',f'Where will {target} look first for the {item}?'])
           if task=='belief' else f'Where is the {item} now?')
        for swap in range(2):
            absent,present=((a,b) if task=='reality' or not swap else (b,a))
            start,end=(y,x) if swap and task=='reality' else (x,y)
            move=f'{present} moved the {item} to the {end}.'
            if order: move=f'The {item} was moved to the {end} by {present}.'
            answer=start if task=='belief' and target==absent else end
            add([intro.format(start=start),f'{absent} {away}.',move,filler,
                 f'{present} knew about the move, but {absent} did not.' if task=='belief' else
                 f'{c} checked both places again.'],q,'the '+answer,
                dict(start=start,end=end,absent=absent,present=present,target=target))
    else:
        x,y=f'{left} {box}',f'{right} {box}'
        position=r.sample(range(3),3)
        q=r.choice(['Was the statement the truth, a mistake, a lie, or unknown?',
                    f'How should we classify what {a} said?',
                    f'Did {a} tell the truth, make a mistake, tell a lie, or is it unknown?'])
        for actual,believed in ((x,x),(y,x),(y,y),(y,None)):
            truth=[item,foil] if actual==x else [foil,item]
            facts=[f'The {x} holds the {truth[0]}.',f'The {y} holds the {truth[1]}.']
            people={x:(a,b,c),y:(c,a,b),None:(b,c,a)}[believed]
            views=[f'{people[0]} thinks the {item} is in the {x}.',
                   f'{people[1]} thinks the {item} is in the {y}.',
                   f'We do not know what {people[2]} thinks.']
            claim=f'{a} tells {d}, "The {item} is in the {x}." {a} wants {d} to believe it.'
            answer=('unknown' if believed is None else 'lie' if believed!=x else
                    'mistake' if actual!=x else 'truth')
            add([*facts[::1-2*order],*(views[i] for i in position),claim],q,answer,
                dict(actual=actual,belief=believed,claim=x,speaker=a))
    assert len({answer for _,answer,_ in pairs})==len(pairs)
    assert all(bag(prompt)==bag(pairs[0][0]) for prompt,_,_ in pairs)
    fam='soc-'+key('|'.join(sorted(p[0] for p in pairs)))
    for prompt,answer,facts in pairs:
        yield dict(source='social',stage=stage,family=fam,task=task,id='soc-'+key(prompt),
                   prompt=prompt,answer=answer,text=prompt+answer,facts=facts)

def main():
    tok=Tokenizer.from_file(str(DATA/'tokenizer.json'))
    r=random.Random(70202)
    OUT.mkdir(exist_ok=True,parents=True)
    seen=set()
    audit={}
    for split,budget in [('val',12500),('train',775000)]:
        path=OUT/f'social.{split}.jsonl'
        counts=Counter()
        with path.with_suffix('.tmp').open('w') as out:
            for stage in range(1,5):
                while counts[stage]<budget:
                    group=list(scene(r,split,stage))
                    if any(row['id'] in seen for row in group): continue
                    sizes=[len(tok.encode(x['text']).ids)+1 for x in group]
                    if max(sizes)>128:
                        counts['skipped_long_families']+=1
                        continue
                    for row,size in zip(group,sizes):
                        seen.add(row['id'])
                        counts[stage]+=size
                        counts[row['task']]+=1
                        out.write(json.dumps(row,ensure_ascii=False)+'\n')
                print(split,stage,counts,flush=True)
        path.with_suffix('.tmp').replace(path)
        audit[split]=dict(counts)
    (OUT/'social.audit.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':
    main()
