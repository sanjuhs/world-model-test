"""Verify before copying the optional functional model into build scratch."""
from pathlib import Path
import sys,hashlib,tarfile
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parents[3]/'reader-optimization'/'buffer'))
from buffer import ASSETS
name='ics55_ecos_sram_256x128_m4'
archive=Path(sys.argv[1])/(name+'.tar.gz')
assert not Path.cwd().is_relative_to(src.parents[4])
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ASSETS['256x128_m4']
with tarfile.open(archive) as f:
    Path('memory.v').write_bytes(f.extractfile(f'{name}/verilog/{name}.v').read())
