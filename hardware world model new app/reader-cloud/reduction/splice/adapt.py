"""Build the two gate benches from the verified RTL harness in scratch."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(serial):
    s = (HERE.parent/'fixed/integrated.sv').read_text()
    def edit(old,new):
        nonlocal s
        if s.count(old)!=1:
            raise ValueError(f'missing or duplicated bench anchor {old}')
        s=s.replace(old,new)
    # Synthesized 65-bit hop is already specialized.
    edit('hop #(.W(65)) node','hop node')
    if not serial:
        return s
    edit('#2000; forever begin slow_clk','#3350; forever begin slow_clk')
    edit('    reg [127:0] damage=0;','')
    edit(' wire [127:0] wire_data=tx_data^damage;', '')
    edit('    rx endpoint(.*);\n    bridge crossing(.*);',(HERE/'serial.svh').read_text())
    start=s.index('        damage <=')
    stop=s.index('        if(commit)',start)
    edit(s[start:stop], '    end\n    always @(posedge rc) if (rst_n) begin\n')
    edit('        if(in_valid && ptr==launched*411)', '''    end
    always @(posedge clk) if (rst_n) begin
        if(in_valid && ptr==launched*411)''')
    edit('!=8000','!=9350')
    edit('        $readmemh({mode,".wire"},rom);','''        $readmemh({mode,".rom"},original);
        $readmemh({mode,".wire"},rom);''')
    edit('        if(launched!=4','''        if(checked[0]!=544 || checked[1]!=544 || checked[2]!=544)
            $fatal(1,"bridge count");
        if(launched!=4''')
    return s


if __name__=='__main__':
    Path('bench.sv').write_text(build(False))
    Path('series.sv').write_text(build(True))
