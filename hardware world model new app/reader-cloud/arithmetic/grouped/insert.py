"""Swap only the 32 W4 products after applying the original gating enables."""
from pathlib import Path
import re
p=Path('stream.v')
s=p.read_text()
anchor='    generate for (i=0; i<8; i=i+1) begin : dot'
assert s.count(anchor)==1
s=s.replace(anchor,'''    genvar col,r;
    wire [95:0] products[0:3];
    generate for (col=0;col<4;col=col+1) begin: lane
        wire [31:0] weights;
        for (r=0;r<8;r=r+1) begin: group
            assign weights[r*4+:4]=w_mul[16*r+4*col+:4];
        end
        grouped shared(x_mul[8*col+:8],weights,products[col]);
    end endgenerate
'''+anchor)
for i in range(4):
    s,n=re.subn(rf'if \(word_valid\) m{i} <= .*?;',f'if (word_valid) m{i} <= products[{i}][12*i+:12];',s)
    assert n==1
p.write_text(s)
