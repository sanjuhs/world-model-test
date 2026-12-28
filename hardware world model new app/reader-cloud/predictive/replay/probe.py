"""Monitor the zero-time-step pulse that an end-of-step VCD can omit."""
from pathlib import Path
import os,re,subprocess
from collections import Counter
from count import saved

def probe():
    src=Path(__file__).resolve().parents[2]
    net=Path(os.environ['NETLIST'])
    bench=(src/'reduction/packer/tb.sv').read_text()
    leaf='_11379_leaf2'
    flops=sorted(re.findall(r'DFF\w+_ASAP7_75t_R\s+(\w+)\s*\(\.CLK\(clknet_\w*07832_leaf2\)',net.read_text()))
    assert len(flops)==16
    lines=['    always @(dut.'+leaf+'.GCLK) $display("EDGE,%0d,%b",$time,dut.'+leaf+'.GCLK);']
    lines.extend('    always @(posedge dut.'+ff+'.CLK) $display("FF,%0d,'+ff+'",$time);' for ff in flops)
    gates=sorted(re.findall(r'ICG\w+_ASAP7_75t_R\s+(\w+)\s*\(',net.read_text()))
    assert len(gates)==293
    lines.extend('    always @(posedge dut.'+name+'.GCLK) $display("GATE,%0d,'+name+'",$time);' for name in gates)
    Path('observed.sv').write_text(bench.replace('endmodule','\n'.join(lines)+'\nendmodule'))
    subprocess.run(['iverilog','-g2012','-s','tb','-o','probe','observed.sv',net,'functional.v'],check=True)
    out=subprocess.check_output(['vvp','./probe','+mode=random'],text=True)
    Path('diagnostic.log').write_text(out)
    assert 'PASS,random,784,288,9365' in out
    rows=[]
    enters=Counter()
    leaves=Counter()
    visits=Counter()
    for line in out.splitlines():
        if line.startswith(('EDGE,','FF,')):
            event,time,value=line.split(',')
            t=int(time)
            if t<1194000 or t>=5898000:continue
            if event=='FF':visits[t]+=1
            elif value=='1':enters[t]+=1
            else:leaves[t]+=1
    for t in sorted(set(enters)|set(leaves)|set(visits)):
        rows.append(dict(gate=leaf,time_ps=t,rises=enters[t],falls=leaves[t],ff_rises=visits[t]))
    saved(Path('diagnostic.csv'),rows)
    print(rows)
if __name__=='__main__':
    probe()
