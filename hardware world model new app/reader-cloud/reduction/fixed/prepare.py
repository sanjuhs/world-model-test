"""Offline framing. Invoke in a private scratch directory to build replay data."""
from functools import reduce
from operator import xor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / 'path'))
import run as path

RESERVED = 0x2ca5
MODES = ('random','quantized','mixed','escapes','maskwalk')


def prefix(word):
    return sum(((word >> (8+4*i)) & 1) << i for i in range(14))


def spread(value):
    return sum(((value >> i) & 1) << (8+4*i) for i in range(14))


def encode(payload):
    if len(payload) != 136 or any(not 0<=x<1<<128 for x in payload):
        raise ValueError('expected 136 unsigned 128-bit words')
    frame = list(payload)+[reduce(xor,payload)]
    forbidden = {prefix(w)^RESERVED for w in frame if prefix(w)>>8==RESERVED>>8}
    mask = next(m for m in range(256) if m not in forbidden)
    encoded = [w ^ spread(mask) for w in frame]
    assert all(prefix(w) != RESERVED for w in encoded)
    return mask, encoded


def save(mode, suffix, values, digits):
    Path(mode+'.'+suffix).write_text(''.join(f'{x:0{digits}x}\n' for x in values))


def build(mode):
    source = 'random' if mode in ('maskwalk','limits') else mode
    path.prepare(source)
    words = [int(v,16) for v in Path(source+'.rom').read_text().split()]
    if mode=='maskwalk':
        # Make the mask differ between consecutive frames without modifying scales.
        for f in range(12):
            candidates = [j for j in range(136*f,136*(f+1)) if j//3%17]
            for n,j in enumerate(candidates[:(f*53)%126+1]):
                words[j] = (words[j] & ~spread(0x3fff)) | spread(RESERVED^n)
        acts = [int(v,16) for v in Path('shared.act').read_text().split()]
        gold = list(path.reference(words,acts))
        peer = [0]*72 + gold[:-72]
        save(mode,'rom',words,32)
        for ext, values in [('gold',gold),('peer',peer),('sum',[x+y for x,y in zip(gold,peer)])]:
            save(mode,ext,[v&((1<<65)-1) for v in values],17)
    if mode=='limits':
        # Endpoint-only patterns. These payloads need not contain valid scales.
        # One makes 136 different masks illegal. The second forces only the
        # original XOR trailer to collide. The third exercises a flat bus.
        saturated = [spread(RESERVED^i) for i in range(136)]
        trailer_hit = [spread(1),spread(RESERVED^1)]+[0]*134
        words = (saturated+trailer_hit+[0]*136)*4
        save(mode,'rom',words,32)
    masks, body, rows = [], [], []
    for f in range(12):
        data = words[f*136:(f+1)*136]
        m, encoded = encode(data)
        masks.append(m)
        body.extend(encoded)
        original = data+[reduce(xor,data)]
        forbidden = {prefix(w)^RESERVED for w in original if prefix(w)>>8==RESERVED>>8}
        rows.append(dict(mode=mode,frame=f,mask=m,forbidden=len(forbidden),
                         previous_escapes=sum(prefix(w)==RESERVED for w in original),
                         new_escapes=sum(prefix(w)==RESERVED for w in encoded)))
    save(mode,'mask',masks,2)
    save(mode,'wire',body,32)
    return rows


if __name__=='__main__':
    for mode in MODES+('limits',):
        print(mode,[row['mask'] for row in build(mode)])
