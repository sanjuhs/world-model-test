#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev=$src/../../stream
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
sed 's/if (stop) begin/if (!rst_n || fault) begin/g' "$prev/stream.v" > stream.v
python3 -B "$prev/clocked/stages.py"
python3 -B "$src/insert.py"
if [ "${2:-}" = fuse ];then python3 -B "$src/fuse.py";fi
cp "$src/grouped.v" .
sed -e "s/-DPIPELINE stream.v/-DPIPELINE -D$1 grouped.v stream.v/"     -e 's/synth -top stream -noabc/synth -flatten -top stream -noabc/'     -e '/^synth -flatten/a\
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 32
' "$prev/pipeline.ys" > pipeline.ys
yosys -s pipeline.ys > synth.log 2>&1 || { tail -20 synth.log;exit 1; }
grep -E 'ICGX4|Chip area' synth.log|tail -3
