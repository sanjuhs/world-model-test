#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
base="$src/../../stream"
python3 -B "$src/generate.py" "$1"
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
echo 'read_liberty -lib -ignore_miss_func tt.lib
read_verilog -DPIPELINE stream.v
synth -top stream -noabc
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 32' > pipeline.ys
sed -n '/^dfflibmap/,$p' "$base/pipeline.ys" >> pipeline.ys
yosys -s pipeline.ys > synth.log 2>&1 || { tail -16 synth.log; exit 1; }
grep -E 'ICGX4H7R|ADDFX1H7R|ADDHX1H7R|DFFQX1H7R|Chip area' synth.log|tail -7
