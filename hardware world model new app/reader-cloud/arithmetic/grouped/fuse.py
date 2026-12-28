"""Capture sums of pairs instead of four products, retain all valid delays."""
from pathlib import Path
p=Path('stream.v')
s=p.read_text()
s=s.replace('reg signed [11:0] m0, m1, m2, m3;','\n        '.join(
 f'wire signed [11:0] m{i}=products[{i}][12*i+:12];' for i in range(4)))
s=s.replace('reg signed [13:0] part;', 'reg signed [13:0] delayed, part;')
start=s.index('            if (word_valid) m0')
end=s.index('            if (valid_pipe[1]) part',start)
s=s[:start]+'''            if (word_valid) s0 <= m0+m1;
            if (word_valid) s1 <= m2+m3;
            if (valid_pipe[0]) delayed <= s0+s1;
''' + s[end:]
s=s.replace('if (valid_pipe[1]) part <= s0+s1;', 'if (valid_pipe[1]) part <= delayed;')
p.write_text(s)
