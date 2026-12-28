"""Insert H7CR core drivers between mapped output flops and boundary."""
from pathlib import Path
p=Path('mapped.v')
s=p.read_text()
assert s.count('.Q(out_valid)')==1 and s.count('.Q(result[')==60
s=s.replace('.Q(out_valid)','.Q(valid_q)').replace('.Q(result[','.Q(word_q[')
buffers='  wire [59:0] word_q;\n  wire valid_q;\n'
buffers+='  BUFX16H7R vd (.A(valid_q), .Y(out_valid));\n'
for i in range(60):
    buffers+=f'  BUFX16H7R od{i} (.A(word_q[{i}]), .Y(result[{i}]));\n'
target='  wire [59:0] result;'
assert s.count(target)==1
p.write_text(s.replace(target,target+'\n'+buffers))
