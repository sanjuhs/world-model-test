"""Optional OpenROAD refresh of the representative binary collection path."""
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile
from model import HERE, N, WIDTH, save, site_pitch

PDK = Path(os.environ['PDK']).resolve()
OR = os.environ.get('OR_BIN', 'openroad')


def verify():
    # Load only the hash manifest and the local verifier. Never download here.
    pins = runpy.run_path(str(HERE.parents[1]/'reader-prototype/digital/fetch_pdk.py'))
    for name, sha in pins['VIEWS'].items():
        if name.endswith('.lef'):
            assert pins['verified'](PDK/Path(name).name, sha)
    for name, sha in pins['LIBS'].items():
        assert pins['verified'](PDK/name, sha)


def metals():
    tech = (PDK/'N551P6M_ecos.lef').read_text()
    for layer in ('MET5', 'MET4'):
        block = tech.split('\nLAYER '+layer+'\n')[1].split('END '+layer)[0]
        def get(k):
            return float(re.search(r'\b'+k+r'\s+([\d.]+)', block)[1])
        w = get('WIDTH')
        yield 1000*(w*get('CPERSQDIST')+2*get('EDGECAPACITANCE')), get('RPERSQ')/w


def build(side, spacing, drive, rc):
    # Each level merges pairs of child buses at their midpoint. Stretch first
    # along X, then Y, continuing to double both dimensions every two levels.
    nets = []
    buf_count = 0
    branches = N*N
    for shift in range(side.bit_length()-1):
        length = site_pitch()*2**shift/2
        n = math.ceil(length/spacing)
        for c, r in rc:
            # One initial leaf buffer, then a mux output at each branch source.
            # Extra refreshers on the interconnect retain full-rail drive.
            for j in range(n):
                typ = 'BUF' if not nets or j else 'MUX2'
                buf_count += branches if typ=='BUF' else 0
                nets.append((typ, length/n, c*length/n, r*length/n))
            branches //= 2
    assert branches == (N//side)**2
    verilog = ['module top(input a, output y);']
    spef = ['''*SPEF "IEEE 1481-1998"
*DESIGN "top"
*DATE "2026"
*VENDOR "local"
*PROGRAM "collection"
*VERSION "1"
*DESIGN_FLOW "PIN_CAP NONE"
*DIVIDER /
*DELIMITER :
*BUS_DELIMITER [ ]
*T_UNIT 1 NS
*C_UNIT 1 PF
*R_UNIT 1 OHM
*L_UNIT 1 HENRY''']
    for i, (typ, length, c, r) in enumerate(nets+[('MUX2',0,0,0)]):
        src = f'n{i-1}' if i else 'a'
        dst = f'n{i}' if length else 'y'
        tie = ",.B(1'b0),.S0(1'b0)" if typ=='MUX2' else ''
        if length:
            verilog.append(f'wire {dst};')
            # One pi-section per repeater segment, no pin capacitance in SPEF.
            spef.append(f'''*D_NET n{i} {c/1e3:.12g}
*CONN
*I b{i}:Y O
*I b{i+1}:A I
*CAP
1 b{i}:Y {c/2e3:.12g}
2 b{i+1}:A {c/2e3:.12g}
*RES
1 b{i}:Y b{i+1}:A {r:.12g}
*END''')
        verilog.append(f'{typ}X{drive}H7R b{i}(.A({src}),.Y({dst}){tie});')
    verilog.append('endmodule')
    return '\n'.join(verilog)+'\n', '\n'.join(spef)+'\n', nets, buf_count


TCL = '''
read_lef $::env(PDK)/N551P6M_ecos.lef
read_lef $::env(PDK)/ics55_LLSC_H7CR_ecos.lef
read_liberty $::env(LIB)
read_verilog main.v
link_design top
read_spef main.spef
create_clock -period 2.0 -name sample
set_input_transition 0.100 [get_ports a]
set_input_delay 0 -clock sample [get_ports a]
set_output_delay 0 -clock sample [get_ports y]
set_load 0.005 [get_ports y]
set_power_activity -input -activity 0.5 -duty 0.5 -clock sample
report_checks -fields {slew cap input_pins} -digits 7
report_power -digits 10
report_check_types -max_slew -max_capacitance -violators
'''


def run(task):
    (corner, v, lib, cells), sinks, spacing, drive = task
    side = N//math.isqrt(sinks)
    rc = tuple(metals())
    verilog, spef, nets, buf = build(side, spacing, drive, rc)
    with tempfile.TemporaryDirectory() as work:
        for name, data in [('main.v',verilog), ('main.spef',spef), ('main.tcl',TCL)]:
            (Path(work)/name).write_text(data)
        p = subprocess.run([OR,'-no_init','-exit','main.tcl'], cwd=work, capture_output=True,
                           env=dict(os.environ, LIB=str(lib), PDK=str(PDK)), text=True, timeout=60)
        log = p.stdout+p.stderr
        if p.returncode or '[WARNING' in log or '[ERROR' in log:
            raise RuntimeError(log)
    arrival = float(re.search(r'([.\d]+) +data arrival time',log)[1])
    power = re.search(r'^Total +([.0-9e+-]+) +([.0-9e+-]+)',log,re.M)
    internal, switch = [float(x)*2e3 for x in power.groups()]  # W * 2 ns to pJ
    # Confirm all stages switch at the declared density by checking C*V².
    total_cap = sum(n[2] for n in nets)
    pin_load = sum(cells[t,drive]['pin'] for t,*_ in nets[1:])+cells['MUX2',drive]['pin']+5
    expected = .25*(total_cap+pin_load)*v**2/1e3
    assert abs(switch/expected-1)<.003, (switch, expected)
    mux = N*N-sinks
    gates = [('BUF',buf),('MUX2',mux)]
    area = WIDTH*sum(n*cells[t,drive]['area'] for t,n in gates)/1e6
    leak = WIDTH*sum(n*cells[t,drive]['leak'] for t,n in gates)/1e6
    levels = 2*(side.bit_length()-1)
    return dict(corner=corner, V=v, drive=drive, spacing_um=spacing, sinks=sinks,
                pitch_um=site_pitch(), x_fF_um=rc[0][0], y_fF_um=rc[1][0],
                x_ohm_um=rc[0][1], y_ohm_um=rc[1][1],
                path_mm=sum(n[1] for n in nets)/1e3, wire_fF=total_cap,
                active_mux=levels, active_buffer=len(nets)+1-levels,
                group_mux=WIDTH*mux, group_buffer=WIDTH*buf, area_mm2_group=area,
                leak_mW_group=leak, arrival_ns=arrival, slack_ns=2-arrival,
                ideal_intervals=math.ceil(arrival/2),
                load_or_slew_violation=int('(VIOLATED)' in log.split('Total ')[-1]),
                wire_pJ_bit=.25*total_cap*v**2/1e3, switch_pJ_bit=switch,
                internal_pJ_bit=internal, path_pJ_bit=internal+switch)


def corners():
    for corner, v in [('tt',1.2),('ss',1.08),('ff',1.32)]:
        lib, = list((PDK/'liberty').glob(f'*_{corner}_*.lib'))
        text = lib.read_text()
        cells = {}
        for drive in (8,16):
            for name in ('BUF','MUX2'):
                block = text.split(f'  cell ({name}X{drive}H7R) {{')[1].split('  cell (')[0]
                def attr(k):
                    return float(re.search(r'\b'+k+r'\s*:\s*([\d.]+)',block)[1])
                cells[name,drive] = dict(pin=attr('capacitance')*1e3, area=attr('area'),
                                         leak=attr('cell_leakage_power'))
        yield corner, v, lib, cells


if __name__=='__main__':
    verify()
    tasks = [(c,s,p,d) for c in corners() for s in (1,4,16)
             for p,d in [(500,8),(500,16),(1000,8)]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        save('paths.csv', pool.map(run, tasks))
