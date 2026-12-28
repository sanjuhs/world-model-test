"""One 64-bit ROM word sent every 32 ns on each 2 Gb/s stripe."""
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'distribution'))
from characterize import PDK, OR, metals, verify
from model import save, read

WIDTH = 64
PERIOD = 32
GUARD = 1.0
QLOAD = 5.0
PITCH = 1e3 * math.sqrt(float(read('../storage-service/limits.csv')[0]['area_mm2'])/.9)
GRIDS = [(8,16), (12,16), (16,16), (32,32)]
STEP = {1:[105,125,150,165,220], 2:[165,195,225,250,325],
        4:[250,330,410,460,550], 8:[450,650,850,940,1350]}


def edges(rows, cols, far=True):
    # Return (axis, length in um, number of parallel edges over whole tree).
    if rows==12:
        # Initial 2 x 3 rectangle. Each vertical triple first merges its
        # outer two nodes, then a second selector adds the aligned center node.
        assert cols==16
        yield 0,PITCH/2,192
        if far:
            yield 1,PITCH,64
        yield 1,1.0,64
        for axis, scale, count in [(0,1,32),(1,1.5,16),(0,2,8),(1,3,4),(0,4,2)]:
            yield axis,scale*PITCH,count
    else:
        assert rows==cols and rows in (16,32) or (rows,cols)==(8,16)
        count = rows*cols
        for level in range(rows.bit_length()-1):
            for dim in range(2):
                yield dim, PITCH*2**level/2, count
                count //= 2
        if cols>rows:
            yield 0,PITCH*4,count
            count //= 2
        assert count==1


def candidate(rows, cols, spacing, far, rc, factor):
    nets = []
    buf = rows*cols
    for axis,length,count in edges(rows,cols,far):
        c,r = rc[axis]
        segments = math.ceil(length/spacing)
        buf += count*(segments-1)
        for j in range(segments):
            nets.append(('BUF' if not nets or j else 'MUX2',length/segments,
                         factor*c*length/segments,factor*r*length/segments))
    return nets,buf


def patterns(factor):
    rc = tuple(metals())
    for rows,cols in GRIDS:
        for drive,spaces in STEP.items():
            seen = set()
            for spacing in spaces:
                nets,buf = candidate(rows,cols,spacing,True,rc,factor)
                if tuple(nets) in seen:
                    continue
                seen.add(tuple(nets))
                for far in ([True,False] if rows==12 else [True]):
                    segments,_ = candidate(rows,cols,spacing,far,rc,factor)
                    for pin in ('A','B'):
                        yield (rows,cols,drive,spacing,far,pin), (segments,buf)


def netlists(stim, slew, terminal):
    v, ports = [], ['input low,input high']
    spef = ['''*SPEF "IEEE 1481-1998"
*DESIGN "top"
*DATE "2026"
*VENDOR "local"
*PROGRAM "striped"
*VERSION "1"
*DESIGN_FLOW "PIN_CAP NONE"
*DIVIDER /
*DELIMITER :
*BUS_DELIMITER [ ]
*T_UNIT 1 NS
*C_UNIT 1 PF
*R_UNIT 1 OHM
*L_UNIT 1 HENRY''']
    tcl = [f'''
read_lef $::env(PDK)/N551P6M_ecos.lef
read_lef $::env(PDK)/ics55_LLSC_H7CR_ecos.lef
read_liberty $::env(LIB)
read_verilog cells.v
link_design top
read_spef lines.spef
create_clock -period {PERIOD} -name sample
set_input_transition {slew} [all_inputs]
set_input_delay 0 -clock sample [all_inputs]
set_output_delay 0 -clock sample [all_outputs]
set_load {terminal/1000} [all_outputs]
set_case_analysis 0 [get_ports low]
set_case_analysis 1 [get_ports high]
set_power_activity -input -activity 0.5 -duty 0.5 -clock sample
set_power_activity -input_ports [get_ports low] -activity 0 -duty 0 -clock sample
set_power_activity -input_ports [get_ports high] -activity 0 -duty 1 -clock sample
''']
    activity = {'active': [], 'high': [], 'low': []}
    for num, ((_,_,drive,_,_,pin),(nets,_)) in enumerate(stim):
        prefix = f'c{num}_'
        ports.append(f'input a{num},output y{num}')
        stages = nets+[('MUX2',0,0,0)]
        for i,(typ,length,c,r) in enumerate(stages):
            src = f'n{prefix}{i-1}' if i else f'a{num}'
            dst = f'n{prefix}{i}' if length else f'y{num}'
            data = 'A' if typ=='BUF' else pin
            activity['active'].extend([f'{prefix}{i}/{data}',f'{prefix}{i}/Y'])
            if typ=='MUX2':
                activity['low'].append(f'{prefix}{i}/'+('B' if data=='A' else 'A'))
                activity['low' if data=='A' else 'high'].append(f'{prefix}{i}/S0')
            tie = '' if typ=='BUF' else (",.B(low),.S0(low)" if pin=='A' else ",.A(low),.S0(high)")
            if length:
                v.append(f'wire {dst};')
                y = f'{prefix}{i}:Y'
                a = f'{prefix}{i+1}:'+('A' if stages[i+1][0]=='BUF' else pin)
                spef.append(f'''*D_NET {dst} {c/1e3:.12g}
*CONN
*I {y} O
*I {a} I
*CAP
1 {y} {c/2e3:.12g}
2 {a} {c/2e3:.12g}
*RES
1 {y} {a} {r:.12g}
*END''')
            v.append(f'{typ}X{drive}H7R {prefix}{i}(.{data}({src}),.Y({dst}){tie});')
        tcl.append(f'''puts "PATH {num}"
report_checks -rise_to [get_ports y{num}] -fields {{slew cap input_pins}} -digits 7
report_checks -fall_to [get_ports y{num}] -fields {{slew cap input_pins}} -digits 7
report_power -instances [get_cells {prefix}*] -digits 10
''')
    for kind,trans,duty in [('active',.5,.5), ('low',0,0), ('high',0,1)]:
        tcl.insert(1, f"set_power_activity -pins [get_pins [list {' '.join(activity[kind])}]] -activity {trans} -duty {duty} -clock sample")
    v = ['module top('+','.join(ports)+');']+v+['endmodule']
    return {'cells.v':v,'lines.spef':spef,'test.tcl':tcl}


def lib_info(lib):
    text = lib.read_text()
    maxslew = float(re.search(r'default_max_transition : ([.0-9]+)',text)[1])
    cells = {}
    for strength in STEP:
        for typ in ('BUF','MUX2'):
            group = text.split(f'  cell ({typ}X{strength}H7R) {{')[1].split('  cell (')[0]
            def attr(k, blob=group):
                return float(re.search(r'\b'+k+r'\s*:\s*([\d.]+)',blob)[1])
            cells[typ,strength] = dict(area=attr('area'),leak=attr('cell_leakage_power'),
                                       max_fF=1e3*attr('max_capacitance'))
            for pin in (('A','B') if typ=='MUX2' else ('A',)):
                cells[typ,strength][pin] = 1e3*attr('capacitance',group.split('pin ('+pin+')')[1])
    return cells,maxslew


def evaluate(corner, terminal=5, factor=1.0):
    label,v = {'tt':('TT1P2V25CCTYP',1.2), 'ss':('SS1P08V125CCMAX',1.08),
               'ff':('FF1P32VM40CCMIN',1.32)}[corner]
    bank, = [a for a in read('../storage-service/limits.csv') if a['corner']==label]
    lib, = list((PDK/'liberty').glob(f'*_{corner}_*.lib'))
    cells,limit = lib_info(lib)
    stim = list(patterns(factor))
    with tempfile.TemporaryDirectory() as work:
        for name, lines in netlists(stim,float(bank['max_slew_ns']),terminal).items():
            (Path(work)/name).write_text('\n'.join(lines)+'\n')
        p = subprocess.run([OR,'-no_init','-exit','test.tcl'], cwd=work, capture_output=True,
                           env=dict(os.environ, LIB=str(lib), PDK=str(PDK)), text=True, timeout=120)
        log = p.stdout+p.stderr
        if p.returncode or '[WARNING' in log or '[ERROR' in log:
            raise RuntimeError(log[:600]+' '+log[-800:])
    rows = []
    for num, ((key,(nets,buf)),section) in enumerate(zip(stim,log.split('PATH ')[1:],strict=True)):
        r,c,d,spacing,far,pin = key
        arrival = [float(x) for x in re.findall(r'\n +([.\d]+) +data arrival time',section)]
        assert len(arrival)==2, section[:600]
        pwr = [list(map(float,row.split()[:2])) for row in section.splitlines()
               if re.search(r' c'+str(num)+r'_\d+$',row)]
        stages = nets+[('MUX2',0,0,0)]
        assert len(pwr)==len(stages), (len(pwr),len(stages),section[-300:])
        internal,switch = [sum(x)*PERIOD*1e3 for x in zip(*pwr)]
        wires = sum(n[2] for n in nets)
        pins = sum(cells[t,d]['A' if t=='BUF' else pin] for t,*_ in stages[1:])+terminal
        expect = .25*(wires+pins)*v*v/1e3
        if abs(switch/expect-1)>.003:
            raise RuntimeError((key,switch,expect))
        terms = [(x.split()[-2],list(map(float,x.split()[:-3]))) for x in section.splitlines()
                 if re.search(r' c'+str(num)+r'_\d+/[ABY] ',x)]
        assert len(terms)==4*len(stages)
        worst_slew = max(x[-3] for _,x in terms)
        end_slew = max(x[-3] for n,x in terms if n==f'c{num}_{len(nets)}/Y')
        caps = [(x[0]*1e3,cells[stages[int(n.split('_')[1].split('/')[0])][0],d]['max_fF'])
                for n,x in terms if n.endswith('/Y')]
        cap_margin = min(m-a for a,m in caps)
        nbuf = buf*WIDTH
        nmux = (r*c-1)*WIDTH
        area = nbuf*cells['BUF',d]['area']+nmux*cells['MUX2',d]['area']
        leak = nbuf*cells['BUF',d]['leak']+nmux*cells['MUX2',d]['leak']
        total = max(arrival)+float(bank['max_Q_ns'])
        assert cells['BUF',d]['A']<QLOAD
        rows.append(dict(rows=r,cols=c,sites=r*c,drive=d,spacing_um=spacing,corner=corner,
                         terminal_fF=terminal,wire_factor=factor,
                         location=('outer'  if far else 'middle') if r==12 else 'all',pin=pin,
                         pitch_um=PITCH,path_mm=factor*sum(x[1] for x in nets)/1e3,
                         muxes=nmux,buffers=nbuf,area_mm2_stripe=area/1e6,leak_mW_stripe=leak/1e6,
                         wire_fF=wires,wire_pJ_bit=.25*wires*v**2/1e3,
                         switch_pJ_bit=switch,internal_pJ_bit=internal,q_pJ_bit=.25*QLOAD*v**2/1e3,
                         pJ_bit=switch+internal+.25*QLOAD*v**2/1e3,arrival_ns=max(arrival),
                         Q_ns=float(bank['max_Q_ns']),total_ns=total,slack_ns=PERIOD-total-GUARD,
                         max_slew_ns=worst_slew,output_slew_ns=end_slew,slew_margin_ns=limit-worst_slew,
                         cap_margin_fF=cap_margin,
                         passes=int(cap_margin>=0 and worst_slew<=limit and total+GUARD<=PERIOD)))
    return rows


def run(terminal,factor):
    with ThreadPoolExecutor(max_workers=3) as pool:
        return [row for block in pool.map(lambda key: evaluate(key,terminal,factor), ['tt','ss','ff']) for row in block]


if __name__=='__main__':
    verify()
    for name,terminal,factor in [('paths',5,1.0),('paths10',10,1.0),('detour',10,1.2)]:
        save(HERE/(name+'.csv'),run(terminal,factor))
