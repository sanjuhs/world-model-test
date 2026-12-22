"""No updates. Stress-test the fixed learned copy readout on small wording shifts."""
import json
from pathlib import Path
from tokenizers import Tokenizer
import torch
from . import phase15_pointer as p

OUT=p.OUT


def transform(text,style):
    story,tail=text.split('\nQ: ')
    if style=='both_wanted':
        story=story.replace(' asked for ',' wanted ')
    elif style=='both_asked':
        story=story.replace(' wanted ',' asked for ')
    elif style=='some':
        story=story.replace(' asked for ',' asked for some ').replace(' wanted ',' wanted some ')
    elif style in ('dinner','breakfast'):
        story=story.replace('At lunch, ',f'At {style}, ')
    elif style=='the':
        story=story.replace(' asked for ',' asked for the ').replace(' wanted ',' wanted the ')
    elif style=='question_the':
        tail=tail.replace('Who wanted ','Who wanted the ')
    elif style=='park':
        story=story.replace('At lunch, ','At the park, ')
    elif style=='fresh':
        story=story.replace(' asked for ',' asked for fresh ').replace(' wanted ',' wanted fresh ')
    elif style=='preamble':
        story=story.replace('At lunch, ','One day, ')
    elif style!='original':
        raise ValueError(style)
    return story+'\nQ: '+tail


@torch.no_grad()
def evaluate(net,head,jobs,tok,style):
    vals=[]
    for j in range(0,len(jobs),48):
        rows=jobs[j:j+48]
        xs=[[2]+tok.encode(transform(tok.decode(tokens[1:]),style)).ids+suffix[:-1] for tokens,suffix in rows]
        if style=='original' and xs!=[prefix+tail[:-1] for prefix,tail in rows]:
            raise ValueError('Detokenization drift')
        x=torch.tensor(xs)
        y=torch.tensor([tail for _,tail in rows])
        states=net.encode(x)[0][-1]
        h=net.norm(states)
        gate,a=head(x,h)
        gate=gate[:,-3:].double()
        att=a[:,-3:].double()
        base=net.logits(states[:,-3:]).double().softmax(-1)
        result=(base*(1-gate)).scatter_add(2,x[:,None,:].expand_as(att),att*gate)
        scores=result.gather(2,y.unsqueeze(-1)).squeeze(-1).log().sum(1)
        vals.extend(zip(scores.tolist(),(result.argmax(-1)==y).all(1).tolist()))
    return p.b.scores(vals)


def run():
    tok=Tokenizer.from_file(str(p.t.DATA/'tokenizer.json'))
    _,counts,probes,identity=p.b.stream()
    ref=json.loads((OUT/'copy.json').read_text())
    if ref['sha256']!=p.t.digest(OUT/'copy.pt') or ref['identity']['reference']!=p.t.digest(OUT/'depth_8.pt'):
        raise ValueError('Model drift')
    net=p.b.initialize(8,counts)
    base=torch.load(OUT/'depth_8.pt',weights_only=True,map_location='cpu')
    if base['identity']['data']!=identity:
        raise ValueError('Changed probes')
    net.load_state_dict(base['weights'])
    head=p.Head(True)
    head.load_state_dict(torch.load(OUT/'copy.pt',weights_only=True,map_location='cpu')['matches'])
    rows={}
    for style in ['original','both_wanted','both_asked','some','preamble','dinner','breakfast','fresh','the','question_the','park']:
        if style in ('the','question_the','park','preamble'):
            for v in probes.values():
                for x,_ in v:
                    if any(not counts[i] for i in tok.encode(transform(tok.decode(x[1:]),style)).ids):
                        raise ValueError('Unexpected unseen token')
        rows[style]={k:evaluate(net,head,v,tok,style) for k,v in probes.items()}
        if style=='original' and any(ref['results'][k]['matches']!=v for k,v in rows[style].items()):
            raise ValueError('Original scores differ')
        print(style,[r['whole'] for r in rows[style].values()],flush=True)
    p.t.p.write_json(OUT/'wording.json',dict(rows=rows,copy_sha256=ref['sha256'],code=p.t.digest(Path(__file__))))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run()
