"""Add data-only enables. All transaction, error and validity bits retain their clocks."""
from pathlib import Path
src = Path('stream.v')
rtl = src.read_text()
def change(old, new):
    global rtl
    assert rtl.count(old) == 1
    rtl = rtl.replace(old, new)
change('w_mul <= word_in;', 'if (x_take) w_mul <= word_in;')
change('x_mul <= x;', 'if (x_take) x_mul <= x;')
for i in range(4):
    change(f'm{i} <=', f'if (word_valid) m{i} <=')
for i in range(2):
    change(f's{i} <=', f'if (valid_pipe[0]) s{i} <=')
change('part <=', 'if (valid_pipe[1]) part <=')
# Only alter scale-unit data assignments in the pipelined implementation.
p, block = rtl.split('    reg finishing;')
for enable, nets in [('drain', ['a', 'b', 'e0']), ('v[0]', ['p00','p01','p10','p11','e1']),
                     ('v[1]', ['low','high','e2']), ('v[2]', ['middle','bottom','top','e3']),
                     ('finishing', ['out_value','out_exp'])]:
    for net in nets:
        block = block.replace(f'        {net} <=', f'        if ({enable}) {net} <=', 1)
src.write_text(p + '    reg finishing;' + block)
