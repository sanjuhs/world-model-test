"""Pack the archived eight-lane traces for $readmemh (lane 0 = low byte)."""
import argparse
import csv
from pathlib import Path


def pack(output):
    source = Path(__file__).resolve().parents[2] / 'experiments/data/slice_payloads.csv'
    traces = {'random': [], 'quantized': []}
    with source.open(newline='') as data:
        for row in csv.DictReader(data):
            words = traces[row['traffic']]
            if int(row['byte_index']) != len(words):
                raise ValueError('Non-sequential byte index')
            word = bytes(int(row[f'lane{i}']) for i in reversed(range(8)))
            words.append(word.hex())
    for mode, key in [('random', 'random'), ('correlated', 'quantized')]:
        if len(traces[key]) != 1024:
            raise ValueError(f'Expected 1024 words in {key}')
        output.mkdir(parents=True, exist_ok=True)
        (output / f'{mode}.hex').write_text('\n'.join(traces[key]) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path.cwd())
    pack(parser.parse_args().directory)
