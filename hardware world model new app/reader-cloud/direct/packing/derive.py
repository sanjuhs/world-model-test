"""Specialize the nine-channel tree to the three live folds of one position."""
from pathlib import Path
src=Path(__file__).resolve().parent
ref=src.parents[1]/'reduction'/'packer'

def derive(name,replacements):
    s=(ref/name).read_text()
    for k,v in replacements:
        assert k in s,(name,k)
        s=s.replace(k,v)
    (src/name).write_text(s)

derive('packer.v',[('72-word','24-word'),('0..71','0..23'),('S+81','S+33'),('[8:0]', '[2:0]'),('[539:0]','[179:0]'),
                   ('[0:8]','[0:2]'),('71','23'),('a<9','a<3'),('b<72','b<24'),('[70:0]','[22:0]')])
derive('tb.sv',[('[8:0]', '[2:0]'),('[539:0]','[179:0]'),('[0:71]','[0:23]'),('lane<9','lane<3'),
                ('in_valid[3]','in_valid[2]'),('y<72','y<24'),('y==71','y==23'),('y<71','y<23'),('0:288','0:96')])

# Extra tests vary issue period and first-valid wait without changing the main traces.
tb=src/'tb.sv'
s=tb.read_text().replace('string mode;', '''string mode;
    integer period,wait_cycles;''')
s=s.replace('cycle<196','cycle<period').replace('repeat(784)','repeat(4*period)')
s=s.replace('        if(mode=="test") begin','''        if (!$value$plusargs("period=%d",period)) period=196;
        if (!$value$plusargs("wait=%d",wait_cycles)) wait_cycles=114;
        if (mode=="late" && (wait_cycles>114 || wait_cycles+34>period)) $fatal(1,"wait");
        if(mode=="test") begin''')
s=s.replace('vector(i,114,1,0);','vector(i,wait_cycles,1,0);')
s=s.replace('PASS,%s,784,%0d,%0d",mode,emitted,edges','PASS,%s,%0d,%0d,%0d",mode,4*period,emitted,edges')
tb.write_text(s)
