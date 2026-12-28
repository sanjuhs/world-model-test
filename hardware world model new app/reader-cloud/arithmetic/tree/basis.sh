#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
python3 -B - "$src" "$1" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from generate import compressor
Path('row.vh').write_text('\n'.join(compressor(int(sys.argv[2][0])))+'\n')
PY
iverilog -g2012 -DTREE_SIM -s sums -o sums "$src/sums.sv"
vvp ./sums > basis.txt || { tail -10 basis.txt; exit 1; }
grep '^PASS independent' basis.txt
