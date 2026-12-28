"""Load and timing screen for 11 off-block memories around a placed controller."""
import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import io
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
from hashlib import sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'limits'))
from limits import ASSETS, NAME, CONFIG, check, read_view, extract, values, render, arc

CORNERS = {'tt':'tt1p2v25cctyp', 'ss':'ss1p08v125ccmax', 'ff':'ff1p32vm40ccmin'}
COUNT = 11*128
GAP = 32.


def port_locations(text):
    check('DIEAREA ( 0 0 ) ( 300000 300000 )' in text and
          'UNITS DISTANCE MICRONS 1000' in text, 'floorplan')
    pins = re.findall(r' - q\[(\d+)\] \+ NET .*?\n.*?\n.*?\n\s+\+ PLACED \( (\d+) (\d+) ', text)
    check(len(pins) == COUNT, 'terminal count')
    return {int(n): (int(x)/1000, int(y)/1000) for n,x,y in pins}


def read_ports(folder):
    xy = port_locations((folder/'ports.def').read_text())
    caps = {k: {} for k in ['min','max']}
    missing = []
    with (folder/'ports.log').open() as report:
        for line in report:
            if line.startswith('Path Type: '):
                mode = line.split()[-1]
            elif '] (in)' in line:
                i = int(line.split('q[')[1].split(']')[0])
                value = round(float(line.split()[0])*1000, 5)
                caps[mode][i] = max(value, caps[mode].get(i, 0))
            elif line.startswith(' clkload'):
                missing.append(line.strip())
            elif 'partially unannotated drivers' in line:
                check(line.startswith('Found 0 '), 'partial parasitics')
    check(len(missing) == 3, 'clock dummy outputs')
    check(all(set(values) == set(xy) for values in caps.values()), 'all ports at both bounds')
    return xy, [max(caps['min'][i], caps['max'][i]) for i in range(COUNT)]


def wire(pdk, number):
    tech = (pdk/'N551P6M_ecos.lef').read_text().split(f'\nLAYER MET{number}\n')[1].split('END MET')[0]
    def get(key):
        return float(re.search(r'\b'+key+r'\s+([\d.]+)',tech)[1])
    w = get('WIDTH')
    return 1000*(w*get('CPERSQDIST')+2*get('EDGECAPACITANCE')), get('RPERSQ')/w


def geometry(lef):
    width, depth = map(float, re.search(r'SIZE ([\d.]+) BY ([\d.]+)', lef).groups())
    check('SYMMETRY X Y R90' in lef, 'rotatable')
    ports = {}
    for pin in lef.split('\nPIN Q[')[1:]:
        index = int(pin.split(']')[0])
        left, low, right, high = map(float, re.search(r'LAYER MET3 ;\s+RECT ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)',pin).groups())
        ports[index] = ((left+right)/2, (low+high)/2)
    check(len(ports) == 128 and all(p[1] < .2 for p in ports.values()), 'Q geometry')
    return width, depth, ports


def summarize(values, key):
    a = sorted(values)
    return {key+'_'+name: value for name,value in [
        ('min',a[0]),('mean',statistics.mean(a)),('p50',statistics.median(a)),
        ('p95',a[math.ceil(.95*len(a))-1]),('max',a[-1])]}


def lengths(geo, xy, config):
    width, depth, pins = geo
    for i in range(COUNT):
        bank, bit = divmod(i,128)
        x,y = xy[i]
        u,v = pins[bit]
        left = config == 'one_side' or bank%2 == 0
        rank = bank if config == 'one_side' else bank//2
        x0 = GAP + rank*(GAP+depth) + v
        dx = (x if left else 300-x) + x0
        dy = abs(y - (150 - width/2 + u))
        factor = 1.25 if config in ('detour','one_side') else 1.
        yield dx*factor,dy*factor


def lookup(lib):
    arcs = [arc(lib.split(f'pin(Q[{i}])')[1].split('pin(')[0], '!CEB & GWEB & !MARE',
                '"rising_edge"') for i in range(128)]
    def envelope(keys):
        tables = [values(a,key,25) for a in arcs for key in keys]
        # Worst of the two polarities on all 128 outputs. At 150 ps clock
        # slew each column is midway between the 100 ps and 200 ps rows.
        return [max((t[10+i]+t[15+i])/2 for t in tables) for i in range(5)]
    return envelope(['cell_rise','cell_fall']), envelope(['rise_transition','fall_transition'])


def interpolate(table, load):
    grid = [5,20,50,100,300]
    check(5 <= load <= 300, 'load outside characterized range')
    k = min(3,bisect_right(grid, load)-1)
    return table[k] + (load-grid[k])*(table[k+1]-table[k])/(grid[k+1]-grid[k])


def evaluate(corner, config, caps, lengths, rc, tables):
    cx, cy, r = rc
    delays, slews = tables
    vals, loads, length = [], [], []
    for i,(dx,dy) in enumerate(lengths):
        cwire = cx*dx + cy*dy
        load = cwire + caps[i]
        loads.append(load)
        length.append(dx+dy)
        if not 5 <= load <= 300:
            continue
        # First moment of a uniform line terminated in the measured pin
        # load. Use the aggregate wire capacitance spread uniformly.
        tau = r*(dx+dy)*(.5*cwire+caps[i])*1e-6
        q = interpolate(delays, load)
        slew = math.hypot(interpolate(slews, load), math.log(7/3)*tau)
        vals.append((q,tau,q+tau,slew))
    voltage = {'tt':1.2, 'ss':1.08, 'ff':1.32}[corner]
    # Sensitivity only. No assumption that these loads are all incremental.
    factor = .25*voltage**2/1000
    return dict(corner=corner,placement=config,ports=COUNT,**summarize(caps,'internal_fF'),
                **summarize(length,'wire_um'),**summarize(loads,'total_fF'),
                random_wire_pJ_bit=factor*(statistics.mean(loads)-statistics.mean(caps)),
                random_total_pJ_bit=factor*statistics.mean(loads),
                above_50fF=sum(v>50 for v in loads),outside_grid=COUNT-len(vals),
                max_CQ_ns=max(r[0] for r in vals),max_RC_ns=max(r[1] for r in vals),
                max_arrival_ns=max(r[2] for r in vals),max_slew_ns=max(r[3] for r in vals),
                after_3p35ns=sum(r[2]>3.35 for r in vals),above_80ps=sum(r[3]>.08 for r in vals))


def model(archives,pdk,folder,corner):
    xy,caps = read_ports(folder)
    name = CORNERS[corner]
    blob = (archives/(NAME+'.tar.gz')).read_bytes()
    check(sha256(blob).hexdigest() == ASSETS[CONFIG], 'archive digest')
    with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as t:
        def data(path):
            return t.extractfile(NAME+'/'+path).read().decode()
        lib = data(f'lib/{NAME}_{name}.lib')
        read_view(lib, extract(archives,CONFIG), name, data('doc/'+NAME+'.ds'))
        geo = geometry(data('lef/'+NAME+'.lef'))
    tables = lookup(lib)
    c3,r3 = wire(pdk,3)
    c4,r4 = wire(pdk,4)
    c5,r5 = wire(pdk,5)
    check(c3 == c4 and r3 == r4 == r5, 'metal consistency')
    rows = []
    for config in ['two_sides','detour','one_side']:
        rc = (c5,c4,r4) if config == 'two_sides' else (c3,c3,r3)
        rows.append(evaluate(corner,config,caps,lengths(geo,xy,config),rc,tables))
    return rows,caps


def run_sta(corner, pdk, screen, folder, script, env):
    lib, = (pdk/'liberty').glob('*_'+corner+'_*lib')
    (folder/script).write_bytes((HERE/script).read_bytes())
    with (folder/(script.split('.')[0]+'.log')).open('w') as output:
        subprocess.run([os.environ.get('OR_BIN','openroad'),'-threads','1','-no_init','-exit',script],
                       env=dict(os.environ, LIB=str(lib), SCREEN=str(screen), **env),
                       cwd=folder,stdout=output,check=True)


def test_paths(corner,pdk,screen,folder,rows):
    settings = dict(HOLD={'tt':'.246','ss':'.452','ff':'.187'}[corner],
                    reference_late='3.35',reference_slew='.080')
    for r in rows:
        if r['outside_grid']:
            continue
        for quantity,field in [('late','max_arrival_ns'),('slew','max_slew_ns')]:
            settings[r['placement']+'_'+quantity] = str(math.ceil(1000*r[field])/1000)
    for tag in ('two_sides','detour'):
        settings[tag+'_slow_late'] = settings[tag+'_late']
        settings[tag+'_slow_slew'] = str(round(2*float(settings[tag+'_slew']),3))
    run_sta(corner,pdk,screen,folder,'risk.tcl',settings)
    result = []
    for section in (folder/'risk.log').read_text().split('CASE ')[1:]:
        tag = section.splitlines()[0]
        late = float(settings[tag+'_late'])
        slew = float(settings[tag+'_slew'])
        idx = re.search(r'Startpoint: q\[(\d+)\]',section)[1]
        line = next(x for x in section.splitlines() if '] (in)' in x).split()
        check(abs(float(line[1])-slew)<1e-5 and abs(float(line[3])-late)<1e-5,'timing assumptions')
        result.append(dict(corner=corner,placement=tag,late_ns=late,slew_ns=slew,
                           worst_port=int(idx),q_setup_ns=float(re.search(r'([-.0-9]+)\s+slack \(',section)[1]),
                           total_setup_ns=float(re.search(r'worst slack max\s+([-.0-9]+)',section)[1]),
                           pin_violations=section.split('Startpoint:')[0].count('(VIOLATED)')))
    check(len(result)==5,'timing sweeps')
    return result


def collect(archives,pdk,screen,corner,scratch):
    folder = scratch/corner
    folder.mkdir()
    run_sta(corner,pdk,screen,folder,'ports.tcl',{})
    rows,caps = model(archives,pdk,folder,corner)
    timing = test_paths(corner,pdk,screen,folder,rows)
    return rows,caps,timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',type=Path,required=True)
    parser.add_argument('--workers',type=int,choices=(1,2,3),default=2)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    pdk = Path(os.environ['PDK']).resolve()
    screen = Path(os.environ['SCREEN']).resolve()
    check((screen/'screen.sdc').read_bytes()==(HERE.parent/'group.sdc').read_bytes(),'constraints')
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {c:pool.submit(collect,args.archives,pdk,screen,c,Path(tmp)) for c in CORNERS}
        data = {c:task.result() for c,task in tasks.items()}
    ports = [dict(port=i, **{c+'_fF':data[c][1][i] for c in CORNERS}) for i in range(COUNT)]
    for file,values in [('ports.csv',ports),('loads.csv',[r for c in CORNERS for r in data[c][0]]),
                        ('setup.csv',[r for c in CORNERS for r in data[c][2]])]:
        target = HERE/file
        content = render(values)
        if args.check:
            check(target.read_text()==content,'stale '+file)
        else:
            target.write_text(content)
        print('Verified',file,len(values),'rows')


if __name__ == '__main__':
    main()
