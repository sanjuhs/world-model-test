"""Merge four signed W4 x I8 multiplies into one exact 14-column Dadda tree."""
from pathlib import Path
import sys,subprocess

HERE=Path(__file__).resolve().parent
STREAM=HERE.parents[1]/'stream'
WIDTH=14
LIMITS=(13,9,6,4,3,2)
CORRECTION=(-4*(7*128+127*8))%(1<<WIDTH)


def compressor(cut):
    # One signed product has seven negative sign-row terms and three
    # negative sign-column terms. NAND inversion adds their place values.
    lines=[]
    heap=[[] for _ in range(WIDTH)]
    for lane in range(4):
        for wi in range(4):
            for xi in range(8):
                n=f'p{lane}_{wi}_{xi}'
                invert='~' if (wi==3)^(xi==7) else ''
                lines.append(f'wire {n}={invert}(w_mul[16*i+{4*lane+wi}] & x_mul[{8*lane+xi}]);')
                heap[wi+xi].append(n)
    for k,col in enumerate(heap):
        if CORRECTION>>k&1:
            col.append("1'b1")
    serial=0
    for target in LIMITS:
        out=[[] for _ in range(WIDTH+1)]
        for k,col in enumerate(heap):
            while len(out[k])+len(col)>target:
                n=3 if len(out[k])+len(col)>target+1 else 2
                assert len(col)>=n
                operands=col[:n]
                del col[:n]
                s,c=f's{serial}',f'c{serial}'
                op='ADDFX1H7R' if n==3 else 'ADDHX1H7R'
                pins=', '.join('.'+name+'('+arg+')' for name,arg in zip(['A','B','CI'],operands))
                lines.extend([f'wire {s}, {c};','`ifdef TREE_SIM',
                              f"assign {{{c},{s}}} = "+" + ".join(operands)+";",
                              '`else',f'{op} u{serial}(.CO({c}), .S({s}), {pins});','`endif'])
                out[k].append(s)
                out[k+1].append(c)
                serial+=1
            out[k].extend(col)
        assert not out[WIDTH]
        heap=out[:WIDTH]
        assert max(map(len,heap))<=target
        if target==cut:
            n=sum(map(len,heap))
            bits=','.join(v for col in heap for v in col)
            lines.append(f'reg [{n-1}:0] mid;')
            lines.append(f'always @(posedge clk) if(word_valid) mid <= {{{bits}}};')
            for col in heap:
                for k in range(len(col)):
                    n-=1
                    col[k]=f'mid[{n}]'
            assert n==0
    for n in range(2):
        data=','.join(col[n] if n<len(col) else "1'b0" for col in reversed(heap))
        lines.append(f'wire [13:0] add{n} = {{{data}}};')
    lines.extend(['reg signed [13:0] part;',
                  'always @(posedge clk) if(valid_pipe[0]) part <= add0+add1;'])
    return lines


def generate(cut,fused=False):
    assert cut in (2,3,4,6)
    s=(STREAM/'stream.v').read_text().replace('if (stop) begin','if (!rst_n || fault) begin')
    Path('stream.v').write_text(s)
    subprocess.run([sys.executable,'-B',str(STREAM/'clocked'/'stages.py')],check=True)
    s=Path('stream.v').read_text()
    start=s.index('        reg signed [11:0] m0')
    end=s.index('        assign sum_out',start)
    block=''.join('        '+line+'\n' for line in compressor(cut))
    block+="""
        reg signed [17:0] acc, held;
        wire signed [17:0] sum = acc + part;
        always @(posedge clk) begin
            // Metadata guarantees a bubble. Clear one cycle before
            // the first add. Keep the publication latency unchanged.
            if (valid_pipe[0] && first_pipe[0]) acc <= 0;
            else if (valid_pipe[1]) acc <= sum;
            if (publish) held <= acc;
        end
"""
    if fused:
        assert cut==2
        # The positive partials total at most 4*255*15=15300.
        # Adding the 14-bit correction 8736 and subtracting 16384
        # restores the true signed dot; no compressor carry past bit 13.
        block=block[:block.index("        reg signed [13:0] part;")]+"""
        reg signed [17:0] acc, held;
        wire signed [17:0] sum = acc + {4'hf,add0} + {4'd0,add1};
        always @(posedge clk) begin
            if (word_valid && start_word) acc <= 0;
            else if (valid_pipe[0]) acc <= sum;
            if (valid_pipe[1] && last_pipe[1]) held <= acc;
        end
"""
    Path('stream.v').write_text(s[:start]+block+s[end:])


if __name__=='__main__':
    generate(int(sys.argv[1][0]),sys.argv[1].endswith('f'))
