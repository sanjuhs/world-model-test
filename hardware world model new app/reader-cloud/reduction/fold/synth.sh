#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/fold.v" "$src/fold.sdc" .
ln -sf "$PDK"/liberty/*_tt_*lib tt.lib
echo 'read_verilog fold.v
synth -top fold -noabc' > synth.ys
if [ "$1" != plain ]; then
    echo 'clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 16' >> synth.ys
fi
sed -n '/^dfflibmap/,$p' "$src/../../stream/pipeline.ys" >> synth.ys
yosys -s synth.ys > synth.log 2>&1 || { tail -16 synth.log; exit 1; }
grep -E 'ICGX4H7R|DFFQX1H7R|Chip area' synth.log|tail -5
