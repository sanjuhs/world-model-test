"""Python reference for three 8-row engines and three simultaneous query positions."""
import sys
from pathlib import Path
import random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'stream'))
from vectors import exact_scaled, inputs, packed, signed, reserved
from stripe import rotate

def vectors():
    rng=random.Random(8585)
    return [[rng.getrandbits(32) for _ in range(512)] for _ in range(3)]

def generate(mode):
    kinds=('random','quantized','edge') if mode=='mixed' else (mode,)*3
    lanes=[rotate(inputs(x if mode!='escapes' else 'random'),136*i) for i,x in enumerate(kinds)]
    if mode=='escapes':
        for words in lanes:
            for i,w in enumerate(words):
                if i%17:
                    for b in range(2,16):
                        w=(w & ~(1<<(4*b))) | (((0x2ca5>>(b-2))&1)<<(4*b))
                    assert reserved(w)
                    words[i]=w
    acts=vectors()
    with open('shared.act','w') as f:
        for group in zip(*acts):
            print(f'{packed(group,32):024x}',file=f)
    with open(mode+'.rom','w') as f:
        for group in zip(*lanes):
            for w in group:
                print(f'{w:032x}',file=f)
    with open(mode+'.expected','w') as f:
        for words in lanes:
            for vec in acts:
                for k in range(32):
                    for row in range(8):
                        dot=sum(signed(words[k*17+1+j//4],4,row*4+j%4)*
                                signed(vec[k*16+j//4],8,j%4) for j in range(64))
                        scale=(words[k*17]>>(16*row)) & 0xffff
                        result,exponent=exact_scaled(dot,scale)
                        last=int(k%8==7 and row==7)
                        print(f'{last:x}{exponent:02x}{result&((1<<29)-1):08x}',file=f)

if __name__=='__main__':
    for mode in ['random','quantized','mixed','escapes']:
        generate(mode)
