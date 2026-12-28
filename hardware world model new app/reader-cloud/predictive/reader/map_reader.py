"""Use the same fixed-frame logic, with or without the idle-reader enables."""
import os,sys,subprocess
from pathlib import Path

SRC=Path(__file__).resolve().parents[2]
root=Path(os.environ['ASAP'])
top=os.environ['TOP']
variant=sys.argv[1]
assert top in ('tx','rx') and variant in ('tx','base','parity','both')
subprocess.run([sys.executable,'-B',SRC/'idle-reader'/'transform.py','rtl',variant],check=True)
libs=sorted((root/'TT').glob('*.lib'))
assert len(libs)==5
script=[f'read_liberty -lib -ignore_miss_func {x}' for x in libs]
script+=['read_verilog reader.v',f'synth -top {top} -flatten -noabc']
if variant in ('parity','both'):
    script.append('clockgate -pos ICGx4_ASAP7_75t_R ENA:CLK:GCLK -tie_lo SE -min_net_size 32')
script+=['dfflibmap -liberty '+str(root/'TT/SEQ.lib'),
         'abc '+' '.join('-liberty '+str(x) for x in libs),
         'hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L',
         'clean','check -assert','stat','write_verilog -noattr -noexpr -nodec -nohex -simple-lhs base.v']
Path('synth.ys').write_text('\n'.join(script)+'\n')
with open('synth.log','w') as f:
    subprocess.run(['yosys','-s','synth.ys'],stdout=f,stderr=subprocess.STDOUT,check=True)
subprocess.run([sys.executable,'-B',SRC/'predictive'/'split.py',top],check=True)
assert Path('mapped.v').read_text().count(' ICGx4_ASAP7_75t_R ')==dict(tx=0,base=0,parity=8,both=16)[variant]
