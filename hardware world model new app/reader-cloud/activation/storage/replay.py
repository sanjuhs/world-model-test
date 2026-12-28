"""Run the public memory model outside the repository, saving only counters."""
from pathlib import Path
import hashlib,tarfile,tempfile,subprocess,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'reader-optimization/buffer'))
from buffer import ASSETS

def replay(folder,check):
    name='ics55_ecos_sram_256x128_m4'
    with tempfile.TemporaryDirectory() as tmp:
        if folder:
            path=folder/(name+'.tar.gz')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==ASSETS['256x128_m4']
            with tarfile.open(path) as archive:
                model=archive.extractfile(f'{name}/verilog/{name}.v').read()
        else:
            model=(HERE/'memory.sv').read_bytes()
        (Path(tmp)/'model.v').write_bytes(model)
        subprocess.run(['iverilog','-g2012','-s','check','-o','check',str(HERE/'pack.v'),
                        str(HERE/'check.sv'),'model.v'],cwd=tmp,check=True,timeout=40)
        output=['test,pauses,prefetch_cycles,slow_cycles,reads,verified_words,underruns,fault']
        for mode,pre in [(0,0),(0,1),(0,2),(0,4),(1,2)]:
            data=subprocess.run(['vvp','check',f'+mode={mode}',f'+pre={pre}'],cwd=tmp,
                                timeout=60,text=True,capture_output=True)
            if data.returncode: raise RuntimeError(data.stdout[-300:])
            line,=[x for x in data.stdout.splitlines() if x.startswith('TRACE,')]
            print(line,flush=True)
            output.append(line)
        text='\n'.join(output)+'\n'
        if check or not folder:
            assert text==(HERE/'replay.csv').read_text()
        else:
            (HERE/'replay.csv').write_text(text)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--archives',type=Path)
    p.add_argument('--check',action='store_true')
    options=p.parse_args()
    replay(options.archives,options.check)
