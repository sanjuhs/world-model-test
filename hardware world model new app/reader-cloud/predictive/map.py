"""Generate identical designs with the ASAP7 7.5-track RVT library."""
from pathlib import Path
import re,os,sys,subprocess

SRC=Path(__file__).resolve().parents[1]
ASAP=Path(os.environ['ASAP'])
T='_ASAP7_75t_R'
ICG='ICGx4'+T

def rtl(top):
    source=Path(top+'.v')
    if top=='stream':
        subprocess.run([sys.executable,'-B',str(SRC/'arithmetic/tree/generate.py'),'2f'],check=True)
        text=source.read_text()
        # Map the positive-output compressor cells to negative outputs.
        def replace(m):
            size,num,carry,total,ports=m.groups()
            inst=('FAx1' if size=='F' else 'HAxp5')+T
            return (f'wire nc{num}, ns{num}; {inst} u{num}(.CON(nc{num}),.SN(ns{num}),{ports});'
                    f'assign {carry}=~nc{num}; assign {total}=~ns{num};')
        text,n=re.subn(r'ADD([FH])X1H7R u(\d+)\(\.CO\((\w+)\), .S\((\w+)\), (.*)\);',replace,text)
        assert n==116,n
    elif top=='bridge':
        subprocess.run([sys.executable,'-B',str(SRC/'reduction/handoff/map.py'),'rtl','1'],check=True)
        text=source.read_text()
    else:
        text=(SRC/'reduction'/top/source).read_text()
        text=text.replace('BUFX16H7R','BUFx16f'+T).replace('BUFX4H7R','BUFx4'+T)
        text=text.replace('ICGX4H7R root (.CK(clk),.E(|in_valid),.ECK(mem_clk));',
                          ICG+" root (.CLK(clk),.ENA(|in_valid),.SE(1'b0),.GCLK(mem_clk));")
    assert 'H7R' not in text
    source.write_text(text)

def synth(top):
    libs=sorted((ASAP/'TT').glob('*.lib'))
    assert len(libs)==5
    script=[f'read_liberty -lib -ignore_miss_func {x}' for x in libs]
    abc=' '.join('-liberty '+str(x) for x in libs)
    minimum=32 if top in ('stream','bridge') else 16
    script+=[f'read_verilog -DPIPELINE -DPHYSICAL -DTREE {top}.v',f'synth -top {top} -flatten -noabc',
             f'clockgate -pos {ICG} ENA:CLK:GCLK -tie_lo SE -min_net_size {minimum}',
             'dfflibmap -liberty '+str(ASAP/'TT/SEQ.lib'),'abc '+abc,
             f'hilomap -hicell TIEHIx1{T} H -locell TIELOx1{T} L',
             'clean','check -assert','stat','write_verilog -noattr -noexpr -nodec -nohex -simple-lhs base.v']
    Path('synth.ys').write_text('\n'.join(script)+'\n')
    with open('synth.log','w') as fp:
        subprocess.run(['yosys','-s','synth.ys'],stdout=fp,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    top=sys.argv[1]
    rtl(top)
    synth(top)
