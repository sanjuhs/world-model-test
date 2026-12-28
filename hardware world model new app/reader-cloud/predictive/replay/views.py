"""Build a temporary functional cell view and prime the idle bridge."""
import re,os
from pathlib import Path

base=Path(__file__).resolve().parents[2]
models=sorted((Path(os.environ['ASAP'])/'verilog'/'stdcell').glob('*.v'))
assert len(models)==5
with Path('functional.v').open('w') as out:
    for model in models:
        s=model.read_text()
        # No timing-check support in Icarus. Alias only the declared delayed
        # input nets. Keep original UDP models, pin polarities and logic.
        s=re.sub(r'\bspecify\b.*?\bendspecify\b','',s,flags=re.S)
        def assign(m):
            aliases=re.findall(r'delayed_([A-Z][A-Z0-9_]*)',m[0])
            return m[0]+''.join(f'\n assign delayed_{p} = {p};' for p in aliases if '__' not in p)
        s,n=re.subn(r'\bwire delayed_[^;]+;',assign,s)
        print(model.name,n)
        out.write(s+'\n')
if os.environ['TOP']=='bridge':
    s=(base/'reduction/handoff/bench.sv').read_text()
    def replace(a,b):
        global s
        assert s.count(a)==1
        s=s.replace(a,b)
    replace('wire in_valid=rst_n && epochs<3', 'wire quiet=$test$plusargs("quiet");\n    wire in_valid=rst_n && epochs<(quiet?1:3)')
    replace('if(total!=4896 || approved!=36 || ptr!=0 || seen[0]!=1632 || seen[1]!=1632 || seen[2]!=1632)',
        '''if(total!=(quiet?1632:4896) || approved!=(quiet?12:36) || ptr!=0 ||
           seen[0]!=(quiet?544:1632) || seen[1]!=(quiet?544:1632) || seen[2]!=(quiet?544:1632))''')
    Path('pace.sv').write_text(s)
