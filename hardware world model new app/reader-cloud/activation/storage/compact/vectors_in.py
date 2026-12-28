"""The first two 512-column strips of the existing seeded 3-position activation stream."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from generate import vectors

words = [a | b<<32 | c<<64 for a,b,c in zip(*vectors())][:256]
with open('source.hex','w') as f:
    for x in words:
        print(f'{x:024x}',file=f)
with open('packed.hex','w') as f:
    for i in range(0,len(words),4):
        group = sum(words[i+j] << (96*j) for j in range(4))
        for k in range(3):
            print(f'{(group>>(128*k))&((1<<128)-1):032x}',file=f)
