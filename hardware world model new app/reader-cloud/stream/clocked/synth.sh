#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
ln -sf "$PDK"/liberty/*_tt_*lib tt.lib
cp "$src"/stream.v "$src"/pipeline.ys .
if [ "$1" != plain ]; then
    # Match the gated RTL experiment in stream/run.sh. Keep fault
    # suppression immediate, but reset drain on the following edge.
    sed 's/if (stop) begin/if (!rst_n || fault) begin/g' "$src/stream.v" > stream.v
    sed '/^synth -top/a\
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 32
' "$src/pipeline.ys" > pipeline.ys
fi
if [ "$1" = deep ]; then python3 -B "$src/clocked/stages.py"; fi
yosys -s pipeline.ys > synth.log 2>&1 || { tail -20 synth.log; exit 1; }
grep -E 'ICGX|Converted.*clock' synth.log | tail -8
