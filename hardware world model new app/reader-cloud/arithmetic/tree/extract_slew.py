"""Use the same VCDs to re-price input transition sensitivity at TT only."""
from pathlib import Path
import re,sys
from extract import HERE,match,save


def prices(root):
    for variant in ('tap16','final','wide'):
        for rx,x in [(50,50),(150,100),(250,150),(410,250),(500,300)]:
            folder=root/'slew'/f'{variant}.{rx:03d}'
            sdc=(folder/'stream.sdc').read_text()
            assert f'set_input_transition 0.{rx:03d} [get_ports rx*]' in sdc
            assert f'set_input_transition 0.{x:03d} [get_ports x]' in sdc
            header,*traces=(folder/'tt.log').read_text().split('ACTIVITY ')
            assert len(traces)==3
            area=int(match(r'^Design area (\d+) um',header))
            setup=float(match(r'^worst slack max +([-0-9.]+)',header))
            hold=float(match(r'^worst slack min +([-0-9.]+)',header))
            records=[]
            for trace in traces:
                mode=trace.splitlines()[0]
                assert mode in ('random','quantized','quiet')
                assert int(match(r'^unannotated +(\d+)',trace))==0
                pins=int(match(r'^vcd +(\d+)',trace))
                a,b,c,p=[1000*float(v) for v in match('^Total +(.+)',trace).split()[:4]]
                assert abs(p-a-b-c)<.00001
                records.append(dict(variant=variant,method='vcd_clock',corner='tt',
                    rx_slew_ps=rx,x_slew_ps=x,activity=mode,area_um2=area,annotated_pins=pins,
                    setup_ns=setup,hold_ns=hold,internal_mW=a,switching_mW=b,leakage_mW=c,
                    total_mW=p))
            assert records[-1]['activity']=='quiet'
            for rec in records:
                dyn=(rec['total_mW']-records[-1]['total_mW'])*1644/8192
                yield dict(**rec,increment_pJ_MAC=dyn if rec['activity']!='quiet' else '')


if __name__=='__main__':
    records=list(prices(Path(sys.argv[1])))
    save(HERE/'slew.csv',records)
    print('slew',len(records))
