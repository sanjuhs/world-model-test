"""Run tied B with the archived token-exact shuffled schedule, one seed per process."""
from argparse import ArgumentParser, Namespace
from hashlib import sha256
import fcntl
import json
from unittest.mock import patch
import torch
from . import progression as p
from .controls import schedule, SEEDS
from .tied_lm import TiedLM

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=SEEDS)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    out=p.RUNS/'mixed_tied64'
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/f'{args.seed}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    schedule_path=p.RUNS/'mixed64'/'schedule.json'
    assert schedule_path.is_file()
    inputs=[p.ROOT/s for s in ('mixed_tied.py','tied_lm.py','progression.py','network.py','controls.py')]
    inputs += [schedule_path,p.DATA/'manifest.json',p.DATA/'tokenizer.json']
    pinned=out/f'{args.seed}_inputs.json'
    digests={s.name:sha256(s.read_bytes()).hexdigest() for s in inputs}
    if pinned.exists():
        assert json.loads(pinned.read_text())==digests
    else:
        p.write_json(pinned,digests)
    print('Reconstructing mixed64 schedule for seed',args.seed,flush=True)
    batches=schedule([p.dataset(stage,'train') for stage in range(1,5)])
    settings=Namespace(kinds=['tied_B'],seeds=[args.seed],stages=4,limit=None,
        width=64,fixed_depth=0,threads=args.threads,batch=24,lr=.003,final_only=False,
        tag=out.name,deadline=None)
    with patch.object(p,'ProgressiveLM',TiedLM):
        for stage,train in enumerate(batches,1):
            p.train_one(settings,'tied_B',args.seed,stage,train,p.dataset(stage,'val'),out)
            saved=json.loads((out/f'tied_B_{args.seed}_s{stage}.json').read_text())
            ref=json.loads((p.RUNS/'mixed64'/f'C_{args.seed}_s{stage}.json').read_text())
            assert all(saved[k]==ref[k] for k in ('steps','targets','depth','parameters'))
    print('All four stages verified against mixed64 C',args.seed,flush=True)

if __name__=='__main__':
    main()
