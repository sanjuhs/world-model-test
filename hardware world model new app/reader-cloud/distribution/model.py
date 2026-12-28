"""Offline comparison of per-group ROM collection topologies."""
import csv
import math
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / 'reduction' / 'fixed'))
import prepare

WIDTH = 128
V = 1.2
ETA = .9
N = 32
DENSITY = .90


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    data = list(rows)
    with (HERE / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=data[0], lineterminator='\n')
        w.writeheader()
        for r in data:
            w.writerow({k: format(x, '.11g') if isinstance(x, float) else x for k, x in r.items()})


def site_pitch():
    return 1e3 * math.sqrt(6 * float(read('../storage-service/limits.csv')[0]['area_mm2']) / DENSITY)


def activity():
    # The stored mask precedes 137 encoded words, no 15-byte TX marker expansion.
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            for mode in ('random', 'quantized', 'mixed'):
                prepare.build(mode)
                masks, words = [[int(s, 16) for s in Path(mode+'.'+suffix).read_text().split()]
                                for suffix in ('mask', 'wire')]
                blob = bytearray()
                for i, mask in enumerate(masks):
                    blob.append(mask)
                    for w in words[137*i:137*i+137]:
                        blob.extend(w.to_bytes(16, 'little'))
                assert len(blob) == 12*2193
                # Ignore the final incomplete line. Reuse the last word as
                # predecessor to count equal rises and falls on a repeating stream.
                data = [int.from_bytes(blob[i:i+16], 'little') for i in range(0, len(blob)-15, 16)]
                for stride in [1, 3]:
                    rises = sum((y & ~data[i-stride]).bit_count() for i, y in enumerate(data))
                    falls = sum((~y & data[i-stride]).bit_count() for i, y in enumerate(data))
                    assert rises == falls
                    yield dict(mode=mode, stride=stride, lines=len(data), bits=WIDTH*len(data),
                               rises=rises, falls=falls, rise_probability=rises/(WIDTH*len(data)),
                               toggle_probability=(rises+falls)/(WIDTH*len(data)))
        finally:
            os.chdir(cwd)


def key(r):
    return tuple(int(r[k]) for k in ('model_B', 'groups', 'period'))


def scenarios():
    cap = {key(r): r for r in read('../storage-service/capacity.csv') if r['packing']=='dense'}
    eng = {key(r): r for r in read('../storage-service/energy.csv')
           if r['packing']=='dense' and r['parallel']=='896'}
    costs = [r for r in read('../cadence/cost.csv') if r['mode']=='random' and r['guard']=='32'
             and r['layout']=='ordered' and r['front']=='predictive' and r['control']=='local'
             and r['clocks']=='on' and r['sink']=='parallel' and key(r) in cap]
    assert len(cap)==len(eng)==len(costs)==18 and {key(r) for r in costs}==cap.keys()
    for c in costs:
        model, g, p = k = key(c)
        a, e = cap[k], eng[k]
        tps = float(c['tps'])
        avg = 8*int(a['read_B'])*tps/float(c['tokens_pass'])*1e-12
        assert abs(avg-8e-3*float(e['read_GBs'])) < 1e-8
        assert abs(float(c['input_W'])-float(e['cadence_input_W'])) < 1e-8
        assert int(a['sets_per_group']) <= N*N
        assert int(a['macros'])==int(a['sets_per_group'])*g*6
        yield dict(model_B=model, groups=g, period=p, sets=int(a['sets_per_group']),
                   raw_mm2=float(a['area_mm2']), tps=tps, read_Tbps=avg,
                   peak_Tbps=g*WIDTH/2*1e-3, base_input_W=float(e['replaced_input_W']))


def results(paths, activity_row):
    rise = float(activity_row['rise_probability'])
    for case in scenarios():
        g = case['groups']
        for row in paths:
            if row['corner']!='tt' or int(row['drive'])!=8 or int(row['spacing_um'])!=500:
                continue
            sinks = int(row['sinks'])
            # Uniform square centers. Mean X and Y distances are side / 4 each.
            side = math.sqrt(case['raw_mm2']/g/sinks)
            cx, cy = (float(row[k]) for k in ('x_fF_um', 'y_fF_um'))
            direct = side/4 * (cx+cy) * V**2 * rise
            tree = float(row['path_pJ_bit'])*rise/.25
            mW = g*float(row['leak_mW_group'])
            avg = case['read_Tbps']
            footprint = g*(site_pitch()*N/1e3)**2
            yield dict(**case, sinks=sinks, data_contacts=g*32*sinks, grid_mm2=footprint,
                       grid_disc_pct=100*footprint/(math.pi*60**2), direct_mean_mm=side/2,
                       direct_pJ_bit=direct, direct_W=avg*direct,
                       input_direct_W=case['base_input_W']+avg*direct/ETA,
                       tree_pJ_bit=tree, tree_W=avg*tree, tree_peak_W=case['peak_Tbps']*tree,
                       tree_leak_mW=mW, tree_mJ_token=1e3*avg*tree/case['tps'],
                       input_tree_W=case['base_input_W']+(avg*tree+mW/1e3)/ETA)


if __name__ == '__main__':
    a = list(activity())
    save('activity.csv', a)
    save('cost.csv', results(read('paths.csv'), a[0]))
