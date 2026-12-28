"""Retain one low dynamic energy candidate under all sampled constraints."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'distribution'))
from model import save


def rows(name="paths"):
    grouped = defaultdict(list)
    with (HERE/(name+'.csv')).open() as f:
        for p in csv.DictReader(f):
            key = tuple(int(p[k]) for k in ('rows','cols','sites','drive','spacing_um'))
            grouped[key].append(p)
    for (r,c,n,d,h), samples in sorted(grouped.items()):
        tt = [x for x in samples if x['corner']=='tt']
        ss = [x for x in samples if x['corner']=='ss']
        def worst(k, block=samples):
            return max(float(w[k]) for w in block)
        def least(k):
            return min(float(w[k]) for w in samples)
        assert len(samples)==(12 if r==12 else 6)
        assert len({(a['corner'],a['pin'],a['location']) for a in samples})==len(samples)
        valid = all(int(w['passes']) for w in samples)
        yield dict(rows=r, cols=c, sites=n, drive=d, spacing_um=h, path_mm=worst('path_mm'),
                   max_ss_ns=worst('total_ns',ss), guard_ns=1, tt_pJ_bit=worst('pJ_bit',tt),
                   tt_leak_mW_stripe=worst('leak_mW_stripe',tt),tt_area_mm2_stripe=worst('area_mm2_stripe',tt),
                   ss_path_ns=worst('arrival_ns',ss), ss_slew_ns=worst('output_slew_ns',ss),
                   tt_wire_pJ_bit=worst('wire_pJ_bit',tt), tt_internal_pJ_bit=worst('internal_pJ_bit',tt),
                   min_slack_ns=least('slack_ns'), min_slew_margin_ns=least('slew_margin_ns'),
                   min_cap_margin_fF=least('cap_margin_fF'),valid=int(valid),
                   terminal_fF=worst('terminal_fF'),wire_factor=worst('wire_factor'))


def choice(all_rows):
    for n in sorted({q['sites'] for q in all_rows}):
        yield min((q for q in all_rows if q['sites']==n and q['valid']),key=lambda q:q['tt_pJ_bit'])


def options(name):
    candidates = list(rows(name))
    yield 'base', candidates
    yield 'choice', list(choice(candidates))
    yield 'reserve', list(choice([w for w in candidates if w['min_cap_margin_fF']>=5 and w['min_slew_margin_ns']>=.1]))


if __name__=='__main__':
    for name,suffix in [('paths',''), ('paths10','10'), ('detour','_detour')]:
        for version,entries in options(name):
            stem = 'candidates' if version=='base' else version
            save(HERE/(stem+suffix+'.csv'), entries)
