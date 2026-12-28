"""Substitute the actual one-macro sequencer in the fixed-frame integration test."""
from pathlib import Path

def specialize(fixed):
    text=(fixed/'integrated.sv').read_text()
    a=text.index('    // Functional single-cycle')
    b=text.index('    integer ap',a)
    text=text[:a]+'''    // One 256 x 128 macro with either one or two resident activation chunks.
    reg [127:0] q=0;
    integer req=0,starts=0,finishes=0;
    wire [7:0] addr;
    wire ceb,done;
    wire issue,ready,feeder_error;
    wire [287:0] x;
    integer split;
    compact feeder(.clk(slow_clk),.rst_n(rst_n),.start(starts==0 && rst_n),
        .trios(12'd4),.switch_at(split[11:0]),.addr(addr),.done(done),
        .take(take),.q(q),.ceb(ceb),.issue(issue),.ready(ready),
        .fault(feeder_error),.x(x));
''' + text[b:]
    a=text.index('        if(issue) begin')
    b=text.index('        for(a=0;',a)
    text=text[:a]+'''        if(starts==0) starts<=1;
        if(done) finishes<=finishes+1;
        if(ceb!==!issue) $fatal(1,"enable");
        if(issue) begin
            if(req>=384 || addr!==(req%96 + ((split!=0 && req>=96*split)?96:0)))
                $fatal(1,"read at %0d from %0d",req,addr);
            q<=memory[addr];
            req<=req+1;
        end
''' + text[b:]
    text=text.replace('memory[0:383]', 'memory[0:255]')
    text=text.replace('$readmemh("shared.act",act);',
                      'split=(mode=="maskwalk") ? 2 : 0;\n        $readmemh({mode,".act"},act);')
    text=text.replace('$readmemh("packed.mem",memory);','$readmemh({mode,".mem"},memory);')
    text=text.replace('if(launched!=4','if(finishes!=1 || launched!=4')
    Path('integration.sv').write_text(text)

def generate(path,mode,split):
    words=[int(x,16) for x in Path(mode+'.rom').read_text().split()]
    original=[int(x,16) for x in Path('shared.act').read_text().split()]
    acts=[original[j%128+128*int(split and j>=128*split)] for j in range(512)]
    bank=[int(x,16) for x in Path('packed.mem').read_text().split()[:192]]+[0]*64
    gold=list(path.reference(words,acts))
    peer=[0]*72+gold[:-72]
    for ext,values,size in [('act',acts,24),('mem',bank,32),('gold',gold,17),
            ('peer',peer,17),('sum',[a+b for a,b in zip(gold,peer)],17)]:
        Path(mode+'.'+ext).write_text(''.join(f'{x&((1<<65)-1) if size==17 else x:0{size}x}\n' for x in values))
