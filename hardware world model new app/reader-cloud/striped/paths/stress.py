"""Check selected drive and spacing without resizing after a routing detour."""
from choose import HERE, options, rows, save


def stress():
    for policy in ['choice','reserve']:
        picks = dict(options('paths10'))[policy]
        for selection in picks:
            for n in ['paths','paths10','detour']:
                fixed, = [c for c in rows(n) if all(c[k]==selection[k] for k in ('sites','spacing_um','drive'))]
                yield dict(policy=policy, **fixed, offset_slack_ns=fixed['min_slack_ns']-2)


if __name__=='__main__':
    save(HERE/'stress.csv',stress())
