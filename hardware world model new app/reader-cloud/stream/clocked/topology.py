"""Reject changed paths or a disconnected output branch before gate replay."""
from pathlib import Path
import re, sys

s = Path(sys.argv[1]).read_text()
def path(name, pin):
    return re.search(r'^ \w+ '+name+r' \([^;]*?\.'+pin+r'\((\w+)\)', s, re.M)[1]

assert path('_16711_', 'Y') == 'net6'
prev = 'net6'
for cell in ('hold674','load_slew16','wire10','wire9','wire8','load_slew7','wire6'):
    assert path(cell, 'A') == prev
    prev = path(cell, 'Y')
assert path('load_slew5', 'A') == prev
if sys.argv[2] == 'before':
    assert prev == 'x_take'
else:
    assert prev.startswith('take_internal')
    assert path('take_driver', 'A') == 'net6' and path('take_driver', 'Y') == 'x_take'
