#!/bin/sh
set -eu
mkdir slow
cp stream.sdc tb.sv reader.v *.hex power.tcl slow
cd slow
ln -s ../opt.odb opt.odb
sed 's/period 2.0/period 4.0/' stream.sdc > slow.sdc
mv slow.sdc stream.sdc
iverilog -g2012 -Ptb.HALF=2000 -Dfunctional -s tb -o gate tb.sv reader.v ../gates.v "$PDK/ics55_LLSC_H7CR.v"
for mode in random quantized quiet; do
    vvp ./gate "+mode=$mode" +dump > "$mode.vcdlog" || { cat "$mode.vcdlog"; exit 1; }
    grep 'VCD cycles=274' "$mode.vcdlog"
done
for corner in tt ss; do
    set -- "$PDK"/liberty/*_${corner}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$corner.log" 2>&1
    grep -E 'worst slack|annotated|^vcd|^Total' "$corner.log"
done
