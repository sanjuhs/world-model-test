"""Repeat the original 128 / 256 window pilot under two more initializations."""
import fcntl
import json
from unittest.mock import patch
import torch
from . import window_v2 as w
def summary():
    rows=['# Does the extra text help?','',
          'The same 403 late validation targets in 77 stories are scored in every condition. Each row compares matched training updates from one starting model. Positive numbers favor 256 tokens, in nats saved per predicted token. Brackets give the paired whole-story bootstrap interval. Each seed sees the same stories.','',
          'The first column compares both training and inference at the two lengths. The second limits inference to 128 or supplies the longer prefix to the same 256-trained checkpoint. The last keeps input length fixed and replaces only the older words. A gain against this control is stronger evidence that content matters.','',
          '| Model | Seed | Deployment | Same model | Real vs unrelated prefix |',
          '|---|---:|---:|---:|---:|']
    for kind in w.ARMS:
        for seed in (101,202,303):
            path=(w.OUT if seed==101 else w.OUT/str(seed))/f'{kind}_summary.json'
            if not path.exists(): continue
            score=json.loads(path.read_text())
            assert score['seed']==seed
            cells=[]
            for key in ('deployed','within_long','versus_donor'):
                v=score[key]
                lo,hi=v['interval']
                cells.append(f"{v['gain_nats']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
            rows.append(f'| {kind} | {seed} | '+' | '.join(cells)+' |')
    rows.extend(['','Only 34 probes have all 256 positions. The others use as much history as is available. A longer input may restore the beginning-of-story marker. [Study design](README.md)'])
    (w.OUT/'results.md').write_text('\n'.join(rows)+'\n')
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    summary()
    for seed in (202,303):
        dest=w.OUT/str(seed)
        dest.mkdir(exist_ok=True)
        with (dest/'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            print('Repeating at seed',seed,flush=True)
            with patch.object(w,'OUT',dest),patch.object(w,'SEED',seed):
                w.run(['tied_B','C','signed'])
            assert (dest/'inputs.json').read_bytes()==(w.OUT/'inputs.json').read_bytes()
            summary()
if __name__=='__main__': main()
