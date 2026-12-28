"""Calculate link-normalized digital costs, pin budgets and phase sensitivities."""
from pathlib import Path
import sys,re
from extract import HERE,read,save,slack,CORNERS,RX,PAYLOAD


def guards(root):
    for build in RX:
        for c in CORNERS:
            text=(root/build/(c+'.guard')).read_text()
            for chunk in text.split('CASE ')[1:]:
                sta,pins=chunk.split('ROUTE')
                late,slew=map(int,sta.splitlines()[0].split())
                setup,hold=slack(sta)
                p={kind:float(x) for kind,x in re.findall(
                    r'_delay/(setup|hold) group core[^()]*\([^()]*\) +[^\n]*? +([-0-9.]+) \((?:MET|VIOLATED)\)',pins)}
                assert set(p)=={'setup','hold'}
                errors=sta.count('(VIOLATED)')
                yield dict(build=build,corner=c,load_fF=30,earliest_ps=270,latest_ps=late,
                           input_slew_ps=slew,setup_ps=setup,hold_ps=hold,
                           input_setup_ps=p['setup'],input_hold_ps=p['hold'],violations=errors,
                           passed=int(min(setup,hold,*p.values())>=0 and not errors))


def loads():
    for row in read(HERE.parent/'physical'/'local_inputs.csv'):
        if row['top']!='bridge' or not row['port'].startswith('rx'):
            continue
        for cap in (20,30,45,100):
            yield dict(corner=row['corner'],port=row['port'],pins=row['width'],load_fF=cap,
                       sink_max_fF=row['peak_fF'],remaining_fF=cap-float(row['peak_fF']))


def pairs():
    rows=read(HERE/'power.csv')
    keyed={(r['build'],int(r['load_fF']),r['mode'],int(r['period'])):r for r in rows}
    for tx,txload,rx in [('tx',2,'base'),('tx',2,'parity'),('tx',2,'both'),('txbuf',20,'both')]:
        for cap in (20,30,45,100):
            for period in (138,196):
                for mode in ('quiet','random','quantized'):
                    a=keyed[tx,txload,mode,period]
                    b=keyed[rx,cap,mode,period]
                    assert int(a['all_corners_ok']) and int(b['all_corners_ok'])
                    total=float(a['total_mW'])+float(b['total_mW'])
                    if mode=='quiet':
                        idle=total
                    yield dict(tx=tx,tx_fF=txload,rx=rx,rx_fF=cap,period=period,mode=mode,
                               payload_Gbps=int(a['payload_bits'])/(period*24),
                               tx_mW=a['total_mW'],rx_mW=b['total_mW'],total_mW=total,
                               incremental_pJ_bit=(total-idle)*period*24/PAYLOAD if mode!='quiet' else None,
                               full_pJ_bit=total*period*24/PAYLOAD if mode!='quiet' else None)


if __name__=='__main__':
    for name,rows in [('guard',list(guards(Path(sys.argv[1])))),('loads',list(loads())),
                      ('pairs',list(pairs()))]:
        save(HERE/(name+'.csv'),rows)
        print(name,len(rows))
