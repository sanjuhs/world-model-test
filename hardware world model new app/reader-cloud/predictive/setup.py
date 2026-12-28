"""Download the selected public ASAP7 RVT views to an external scratch directory."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
SHA='511b116c6820eda13c7af5971b774710f8a7ff1a'
PREFIX='flow/platforms/asap7/'
URL='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/'+SHA+'/'+PREFIX

def selected(t):
    out={}
    for r in t['tree']:
        p=r['path'].removeprefix(PREFIX)
        if p==r['path'] or r['type']!='blob':continue
        if (p in ('config.mk','README.md','setRC.tcl','openRoad/make_tracks.tcl','fastroute.tcl',
                  'lef/asap7_tech_1x_201209.lef','lef/asap7_tech_1x_260907.lef',
                  'lef/asap7sc7p5t_28_R_1x_220121a.lef')
            or ('RVT' in p and 'FAKE' not in p and r['size']>500 and
                (p.startswith('lib/NLDM/') or p.startswith('verilog/stdcell/')))):
            out[p]=r['sha']
    assert len(out)==28
    return out

def download(root,files):
    assert HERE.parent not in root.resolve().parents and not root.resolve().is_relative_to(HERE.parents[2])
    def get(pair):
        key,sha=pair
        path=root/key
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            subprocess.run(['curl','-fsSL','--retry','3',URL+key,'-o',str(path)],check=True)
        data=path.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==sha,key
        if key.startswith('lib/'):
            target=root/key.split('_RVT_')[1][:2]/(key.split('asap7sc7p5t_')[1].split('_')[0]+'.lib')
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(gzip.decompress(data) if path.suffix=='.gz' else data)
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(get,files.items()))
    print('verified',len(files),'platform inputs')

if __name__=='__main__':
    download(Path(sys.argv[1]),json.loads((HERE/'manifest.json').read_text()))
