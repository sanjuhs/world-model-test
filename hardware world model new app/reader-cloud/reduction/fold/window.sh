#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir window
cd window
ln -s ../opt.odb .
for f in ../*.vcd; do ln -s "$f" .; done
cp ../fold.sdc .
cat >> fold.sdc <<'SDC'
# Additional wire budget relative to isolated tap16 at 5 fF.
set_input_delay -clock word -max 2.60 [get_ports in_commit]
set_input_transition -max 0.45 [get_ports {in_commit in_value* in_valid}]
set_input_transition -max 0.25 [get_ports in_exp*]
set_input_transition -max 0.60 [get_ports in_fault]
SDC
sh "$src/measure.sh" > power.txt
grep -h '^worst slack\|VIOLATED' tt.log ss.log ff.log |head -14
