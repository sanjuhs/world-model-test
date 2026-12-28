"""Balanced clock tree sensitivity, one representative leg with branch multiplicities."""
from concurrent.futures import ThreadPoolExecutor
import csv, math, os, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'distribution'))
from characterize import PDK, OR, metals, verify
from model import save, read
PITCH = 1e3*math.sqrt(float(read('../storage-service/limits.csv')[0]['area_mm2'])/.90)
GRIDS = [(8,16),(12,16),(16,16),(32,32)]
SIZES = [(4,250),(4,380),(8,350),(8,550),(8,750),(12,700),(12,950),(16,1100)]
TAGS = ['short','nominal','long']


def leg(r,c,tag,distance,drive,skew,rc):
    # Eight bands along the smaller dimension for rectangular patches, or
    # more horizontal branches for square patches to reduce fF per mm.
    a,b = (1,0) if r<c else (0,1)
    lengths = [c*PITCH,r*PITCH]
    segments = [('BUFX8',1,1.0,rc[0][0],rc[0][1])]
    for level,(dim,scale) in enumerate([(a,2),(b,1),(a,1),(b,.5),(a,.5)]):
        if tag=='short' and level==4:
            scale=.10
        L = scale*lengths[dim]*(1.2 if tag=='long' else 1)
        # Inverter pairs maintain phase and reduce accumulated duty distortion.
        n = 2*math.ceil(L/(2*distance))
        l = L/n * (1.02 if skew else 1.0)
        segments.extend([(f'INVX{drive}',2**(level+1),l,l*rc[dim][0],l*rc[dim][1])]*n)
    segments.append(('BUFX16',32,0.,0.,0.))
    return segments


def cells(lib):
    text = lib.read_text()
    out = {}
    for name in ['BUFX8','BUFX16','INVX4','INVX8','INVX12','INVX16']:
        block = text.split('  cell ('+name+'H7R) {')[1].split('  cell (')[0]
        def get(k):
            return float(re.search(r'\b'+k+r'\s*:\s*([\d.]+)',block)[1])
        out[name] = (get('capacitance')*1e3,get('max_capacitance')*1e3)
    return out


def chains():
    rc = tuple(metals())
    for r,c in GRIDS:
        for tag in TAGS:
            seen = set()
            for d,h in SIZES:
                shape = leg(r,c,tag,h,d,False,rc)
                if tuple(shape) in seen:
                    continue
                seen.add(tuple(shape))
                for skew in [0,1]:
                    path = leg(r,c,tag,h,d,skew,rc)
                    yield (r,c,tag,d,h,skew),path


def files(designs,pins,load):
    v,ports = [],[]
    spef = ['''*SPEF "IEEE 1481-1998"
*DESIGN "top"
*DATE "2026"
*VENDOR "local"
*PROGRAM "clock"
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
read_verilog leg.v
link_design top
read_spef leg.spef
create_clock -name virtual -period 2.0
set_input_transition 0.050 [all_inputs]
set_input_delay 0 -clock virtual [all_inputs]
set_output_delay 0 -clock virtual [all_outputs]
set_load {load/1000} [all_outputs]
set_power_activity -input -activity 2 -duty 0.5 -clock virtual
''']
    for n,(_,stages) in enumerate(designs):
        ports.append(f'input a{n}, output y{n}')
        prefix = f'c{n}_'
        for i,(typ,m,l,c,r) in enumerate(stages):
            src = f'n{prefix}{i-1}' if i else f'a{n}'
            dst = f'n{prefix}{i}' if l else f'y{n}'
            if l:
                v.append(f'wire {dst};')
                # Two identical head cells at a split. Add the other input
                # capacitance explicitly and weight its downstream power separately.
                sibling = pins[stages[i+1][0]][0] if stages[i+1][1]==2*m else 0.
                a,b = f'{prefix}{i}:Y',f'{prefix}{i+1}:A'
                spef.append(f'''*D_NET {dst} {(c+sibling)/1e3:.12g}
*CONN
*I {a} O
*I {b} I
*CAP
1 {a} {c/2e3:.12g}
2 {b} {(c/2+sibling)/1e3:.12g}
*RES
1 {a} {b} {r:.12g}
*END''')
            v.append(f'{typ}H7R {prefix}{i}(.A({src}),.Y({dst}));')
        tcl.append(f'''puts "PATH {n}"
report_checks -rise_to [get_ports y{n}] -fields {{slew cap input_pins}} -digits 7
report_checks -fall_to [get_ports y{n}] -fields {{slew cap input_pins}} -digits 7
report_power -instances [get_cells {prefix}*] -digits 10
''')
    v = ['module top('+','.join(ports)+');']+v+['endmodule']
    return {'leg.v':v,'leg.spef':spef,'run.tcl':tcl}


def simulate(corner):
    v = {'tt':1.20,'ss':1.08,'ff':1.32}[corner]
    with (HERE/'leaf.csv').open() as f:
        load, = [float(r['max_fF']) for r in csv.DictReader(f) if r['corner']==corner]
    lib, = (PDK/'liberty').glob('*_'+corner+'_*.lib')
    pins = cells(lib)
    designs = list(chains())
    with tempfile.TemporaryDirectory() as tmp:
        for name,lines in files(designs,pins,load).items():
            (Path(tmp)/name).write_text('\n'.join(lines)+'\n')
        p = subprocess.run([OR,'-no_init','-exit','run.tcl'],cwd=tmp,env=dict(os.environ,LIB=str(lib),PDK=str(PDK)),
                           capture_output=True,text=True,timeout=150)
        log = p.stdout+p.stderr
        if p.returncode or '[WARNING' in log or '[ERROR' in log:
            raise RuntimeError(log[:500]+log[-800:])
    rows = []
    for n,((key,stages),s) in enumerate(zip(designs,log.split('PATH ')[1:],strict=True)):
        r,c,tag,drive,spacing,skew = key
        rise,fall = [float(x) for x in re.findall(r'\n +([\d.]+) +data arrival time',s)]
        power = [(int(x.split()[-1].split('_')[1]),list(map(float,x.split()[:3])))
                 for x in s.splitlines() if re.search(r' c'+str(n)+r'_\d+$',x)]
        assert len(power)==len(stages)
        internal,switch,leak = [sum(z[j]*stages[i][1]*1000 for i,z in power) for j in range(3)]
        wire = sum(x[1]*x[3] for x in stages)
        pin = sum(x[1]*pins[x[0]][0] for x in stages)
        # Primary input capacitance is not billed by report_power.
        root = pins[stages[0][0]][0]*v*v*.0005
        coeff = v*v*.0005
        assert abs((switch+root)/((wire+pin+32*load)*coeff)-1)<.003, (key,switch,wire,coeff)
        terms = [(int(x.split()[-2].split('_')[1].split('/')[0]),x.split()[-2][-1],list(map(float,x.split()[:-3])))
                 for x in s.splitlines() if re.search(r' c'+str(n)+r'_\d+/[AY] ',x)]
        assert len(terms)==4*len(stages)
        slots = len(terms)//2
        worst = max(x[-3] for _,_,x in terms)
        leaf = max(x[-3] for i,t,x in terms if t=='Y' and i+1==len(stages))
        margin = min(pins[stages[i][0]][1]-x[0]*1e3 for i,t,x in terms if t=='Y')
        width = min(1-abs(x[-1]-y[-1]) for (_,_,x),(_,_,y) in zip(terms[:slots],terms[slots:]))
        rows.append(dict(rows=r,cols=c,sites=r*c,tag=tag,drive=drive,spacing_um=spacing,corner=corner,
            extra_pct=2*skew,load_fF=load,levels=len(stages),cells=sum(x[1] for x in stages),
            group_mm=sum(x[1]*x[2] for x in stages)*.001,leg_mm=sum(x[2] for x in stages)*.001,
            wire_pF=wire*.001,wire_mW=wire*coeff,pin_mW=pin*coeff,leaf_mW=32*load*coeff,
            switching_mW=switch+root,internal_mW=internal,leakage_mW=leak,total_mW=switch+root+internal+leak,
            rise_ns=rise,fall_ns=fall,high_ns=1+fall-rise,min_pulse_ns=width,
            worst_slew_ns=worst,leaf_slew_ns=leaf,cap_margin_fF=margin,
            valid=int(width>=.70 and worst<=.795659 and leaf<=.050 and margin>=0)))
    return rows


if __name__=='__main__':
    verify()
    with ThreadPoolExecutor(max_workers=3) as pool:
        save(HERE/'clock.csv',[row for block in pool.map(simulate,['tt','ss','ff']) for row in block])
