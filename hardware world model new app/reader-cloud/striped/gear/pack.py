"""Build a balanced synthetic stream from the actual encoded frame sources."""
from pathlib import Path
import sys

fixed=Path(__file__).resolve().parents[2]/'reduction/fixed'
sys.path.insert(0,str(fixed))
from prepare import build,RESERVED


def marker(mask):
    bits=(RESERVED<<2)|(mask<<16)|((mask^255)<<24)
    return sum(((bits>>i)&1)<<(4*i) for i in range(32))


def workload(mode):
    build(mode)
    src=[int(x,16) for x in Path(mode+'.wire').read_text().split()]
    masks=[int(x,16) for x in Path(mode+'.mask').read_text().split()]
    assert len(src)==137*12 and len(masks)==12
    # One representative trio on each of 32 data lanes. Reassemble the
    # concatenated nibble stream into low-nibble-first 64-bit source words.
    tape=[]
    for lane in range(32):
        for f in range(lane%4*3,lane%4*3+3):
            for bus in [marker(masks[f]),*src[f*137:(f+1)*137]]:
                tape.append((bus>>(4*lane))&15)
    assert len(tape)==32*414
    Path(mode+'.gold').write_text(''.join(f'{q:x}\n' for q in tape))
    words=[sum(n<<(4*b) for b,n in enumerate(tape[j:j+16])) for j in range(0,len(tape),16)]
    Path(mode+'.hex').write_text(''.join(f'{word:016x}\n' for word in words))


if __name__=='__main__':
    for mode in ['random','quantized']:
        workload(mode)
