#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
fixed="$src/../fixed"
python3 -B "$fixed/prepare.py" > prepare.log
iverilog -g2012 -Dfunctional -s pace -o pace "$src/bench.sv" "$fixed/reader.v" gates.v "$PDK/ics55_LLSC_H7CR.v"
for mode in random quantized maskwalk escapes; do
    for period in 138 196; do
        tag=${mode}_$period
        vvp pace "+mode=$mode" "+period=$period" +phase=0 "+vcd=$tag.long" > "$tag.pass" || { tail "$tag.pass";exit 1; }
        grep '^PASS,' "$tag.pass"
        awk '/^\$dumpoff/{exit} {print}' "$tag.long" > "$tag.vcd"
        rm "$tag.long"
    done
done
sed -e 's@three/cross_clock@pace/dut@g' -e 's/foreach tag {random quantized quiet}/foreach tag {random_138 random_196 quantized_138 quantized_196 maskwalk_138 maskwalk_196 escapes_138 escapes_196}/' activity.tcl > pace.tcl
for c in tt ss ff;do
   set -- "$PDK"/liberty/*_${c}_*lib
   LIB="$1" "$OR_BIN" -threads 1 -no_init -exit pace.tcl > "$c.pace" 2>&1 || { tail "$c.pace";exit 1; }
done
