"""Choose a near-median repeating block of four contiguous fixed-frame words."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import subprocess,sys
import numpy as np
from cells import HERE,a,CACHE,save
from channel import one
from budget import only,DIGITAL

def trace(path,mode):
    """Reconstruct fixed TX outputs in the active 12-frame gate window."""
    body=[int(x,16) for x in (path/(mode+'.wire')).read_text().split()]
    masks=[int(x,16) for x in (path/(mode+'.mask')).read_text().split()]
    assert len(body)==1644 and len(masks)==12
    stream=[]
    for i,mask in enumerate(masks):
        symbol=(0x2ca5<<2)|(mask<<16)|((255-mask)<<24)
        stream.append(sum(((symbol>>lane)&1)<<(4*lane) for lane in range(32)))
        stream.extend(body[137*i:137*(i+1)])
    flips=sum((a^b).bit_count() for a,b in zip(stream,stream[-1:]+stream[:-1]))
    ref=only(DIGITAL/'activity.csv',build='tx',mode=mode,period=138)
    assert int(ref['output_flips'])==flips
    return stream

def phases(words):
    return np.asarray([[((w>>(4*j+p))&1) for j in range(32)] for w in words for p in range(4)])

def stats(bits):
    return np.asarray([np.count_nonzero(bits!=np.roll(bits,d,axis=0)) for d in (1,4)]
                      +[np.count_nonzero(bits[:,1:]!=bits[:,:-1])],dtype=float)

def select(mode,words):
    full=phases(words)
    scores=np.array([stats(full[i:i+16]) for i in range(0,len(full)-15,4)])
    med=np.median(scores,axis=0)
    # Primary criterion: nearest cyclic serial and phase-change medians.
    # Resolve ties by across-lane Hamming distance, then earliest index.
    error=((scores-med)**2)
    idx=min(range(len(scores)),key=lambda i:(sum(error[i,:2]),error[i,2],i))
    pick=words[idx:idx+4]
    info=dict(pattern=mode,trace_words=len(words),candidates=len(scores),first_word=idx,
              frame=idx//138,beat=idx%138,
              trace_sha256=sha256(b''.join(w.to_bytes(16,'little') for w in words)).hexdigest())
    for i,label in enumerate(('serial','phase','adjacent_lanes')):
        denominator=512 if i<2 else 496
        info[label+'_full_fraction']=stats(full)[i]/(len(full)*(32 if i<2 else 31))
        info[label+'_median_count']=med[i]
        info[label+'_selected_count']=scores[idx,i]
        info[label+'_selected_fraction']=scores[idx,i]/denominator
    info.update({f'word{i}_hex':f'{w:032x}' for i,w in enumerate(pick)})
    return info,phases(pick)

def samples():
    with TemporaryDirectory(prefix='fixed-frame-') as path:
        subprocess.run([sys.executable,'-B',HERE.parent/'reduction/fixed/prepare.py'],cwd=path,
                       check=True,stdout=subprocess.DEVNULL)
        return [select(mode,trace(Path(path),mode)) for mode in ('random','quantized')]

def replay(item):
    tag,(info,bits)=item
    case=tag,'boost',info['pattern'],32,10,6
    result=one(case,bits)
    assert result['toggles']==info['phase_selected_count']
    return dict(**result,**{k:v for k,v in info.items() if k!='pattern'})

if __name__=='__main__':
    chosen=samples()
    save(HERE/'windows.csv',[info for info,_ in chosen])
    if '--select' not in sys.argv:
        a.base.fetch(CACHE)
        with ThreadPoolExecutor(4) as pool:
            save(HERE/'encoded.csv',list(pool.map(replay,((t,x) for t in ('tt','ss') for x in chosen))))
