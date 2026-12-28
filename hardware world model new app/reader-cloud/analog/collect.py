"""Validate and merge the one-row array reports emitted by parallel workers."""
import argparse
import csv
import hashlib
from pathlib import Path

import array32 as a


def collect(folder, require_all=True):
    expected={c.name:c for c in a.cases()}
    rows={}
    for f in sorted(folder.rglob('*.csv')):
        if f.stem not in expected:
            continue
        c=expected[f.stem]
        with f.open() as handle:
            row,=csv.DictReader(handle)
        if row['name']!=c.name or int(row['checked'])!=c.nbytes*8*c.lanes:
            raise ValueError(f'incomplete {f.stem}')
        if c.name in rows and rows[c.name]!=row:
            raise ValueError(f'differing duplicate for {c.name}')
        h=hashlib.sha256(a.deck(c,a.payload(c)).encode()).hexdigest()
        if h!=row['sha256']:
            raise ValueError(f'netlist mismatch for {f.stem}')
        rows[c.name]=row
    if require_all and set(expected)!=set(rows):
        raise RuntimeError('Missing '+','.join(sorted(set(expected)-set(rows))))
    return [rows[name] for name in expected if name in rows]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path,default=Path('array.csv'))
    args=parser.parse_args()
    data=collect(args.folder)
    with args.out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    print(len(data),'verified decks,',sum(int(x['pass_screen']) for x in data),'analog guards passed')
