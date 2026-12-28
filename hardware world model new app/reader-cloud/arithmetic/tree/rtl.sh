#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
base="$src/../../stream"
python3 -B "$src/generate.py" "$1"
python3 -B "$base/vectors.py" --pipelined > vectors.log
iverilog -g2012 -DPIPELINE -DTREE_SIM -Ptb.HALF=3000 -s tb -o sim "$base/tb.sv" "$base/../digital/reader.v" stream.v
for mode in random quantized quiet edge stall1 stall2 stall3 abort bad_scale silent_flip; do
    vvp ./sim "+mode=$mode" > "$mode.rtl" || { tail -5 "$mode.rtl"; exit 1; }
    grep "^PASS $mode " "$mode.rtl"
done
