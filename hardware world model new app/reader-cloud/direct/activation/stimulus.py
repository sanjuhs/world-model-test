"""Recover the real three-way activation-consume pattern for fixed frames."""
import sys
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
FIXED=BASE/'reduction/fixed'
sys.path.insert(0,str(FIXED))
from prepare import build,path

build('maskwalk')
s=(FIXED/'integrated.sv').read_text()
assert s.count('endmodule')==1
Path('trace.sv').write_text(s.replace('endmodule','''always @(posedge slow_clk)
    if(rst_n) $display("TAKE,%0d,%0d",$time,take);
endmodule'''))
subprocess.run(['iverilog','-g2012','-DPIPELINE','-DPREFIX','-s','path','-o','trace',
                'trace.sv',FIXED/'reader.v',*(BASE/s for s in path.SOURCES[1:])],check=True)
for period in (138,196):
    for phase in range(3):
        lines=subprocess.check_output(['vvp','trace','+mode=maskwalk',f'+period={period}',
                                       f'+phase={phase}','+w0=0','+w1=0','+w2=0','+w3=0'],text=True)
        assert 'PASS,maskwalk' in lines
        takes=[int(row.split(',')[2]) for row in lines.splitlines() if row.startswith('TAKE,')]
        first=next(i for i,x in enumerate(takes) if x)
        burst=takes[first:first+period]
        assert burst*4==takes[first:first+4*period]
        assert not any(takes[first+4*period:])
        assert all(sum((n>>i)&1 for n in burst)==128 for i in range(3))
        Path(f'take{period}_{phase}.hex').write_text(''.join(f'{x:x}\n' for x in burst))
        print(period,phase,'cycles',len(burst),'first ten',burst[:10])
