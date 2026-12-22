"""Does the final phase erase earlier lessons? Measure frozen C checkpoints on the same v1 validation rows."""
from statistics import mean
import json
import torch
from . import progression as p, final_exam
from .phase2_train import OUT,SEEDS,sha
def main():
    torch.set_num_threads(1)
    folder=OUT/'order'
    folder.mkdir(exist_ok=True,parents=True)
    val={i:p.dataset(i,'val') for i in range(1,5)}
    results={}
    for tag in ['growing64','mixed64']:
        for stage in [3,4]:
            for seed in SEEDS:
                path=p.RUNS/tag/f'C_{seed}_s{stage}.pt'
                key=tag+'_'+path.stem
                dest=folder/(key+'.json')
                entry=json.loads(dest.read_text()) if dest.exists() else {}
                if entry.get('hash')!=sha(path):
                    cp=torch.load(path,map_location='cpu',weights_only=True)
                    net=p.ProgressiveLM('C',64,2*stage)
                    net.load_state_dict(cp['weights'])
                    entry=final_exam.evaluate(val,net=net)
                    entry['hash']=sha(path)
                    p.write_json(dest,entry)
                results[tag,stage,seed]=entry['stages']
                print(key,[round(s['all']['ce'],4) for s in entry['stages'].values()],flush=True)
    lines=['# The last training phase and earlier material','',
        'Mean next-token loss in nats on identical validation examples. Negative change means improvement. The last phase adds two blocks and 4,000,892 targets in both conditions. Only the staged schedule presents exclusively lesson four at that point. A worsening score on a previous lesson is compatible with interference or recency. The comparison cannot distinguish either from changes in attention or the effect of growth.','',
        '| Schedule | Lesson tested | Six layers | Eight layers | Change | Seeds improved |',
        '|---|---:|---:|---:|---:|---:|']
    for tag in ['growing64','mixed64']:
        for i in range(1,5):
            before,after=[[results[tag,k,seed][str(i)]['all']['ce'] for seed in SEEDS] for k in (3,4)]
            better=sum(a<b for b,a in zip(before,after))
            lines.append(f'| {tag} | {i} | {mean(before):.4f} | {mean(after):.4f} | {mean(after)-mean(before):+.4f} | {better}/3 |')
    (folder/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': main()
