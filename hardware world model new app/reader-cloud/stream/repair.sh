#!/bin/sh
set -eu
mkdir repaired
cp guard.tcl reader.v tb.sv power.tcl repair.tcl gate.sh *.hex repaired/
sed 's/period 2.0/period 5.0/' stream.sdc > repaired/stream.sdc
cd repaired
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit repair.tcl > route.log 2>&1
grep -E '^Design area|worst slack' route.log
HALF=2500 sh gate.sh

# Repeat the same routed design with a wider RX arrival window and uncertainty.
mkdir guarded
cp *.hex tb.sv reader.v power.tcl guarded/
cp ../guard.tcl .
for corner in tt ss ff; do
    set -- "$PDK"/liberty/*_${corner}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit guard.tcl > "$corner.guard" 2>&1
done
sed 's/period 5.0/period 5.5/' stream.sdc > guarded/stream.sdc
sed -n '/^set_clock_uncertainty/,/^set_input_delay .*min/p' guard.tcl >> guarded/stream.sdc
cd guarded
ln -s ../opt.odb opt.odb
ln -s ../gates.v gates.v
HALF=2750 sh ../gate.sh

# 1:3 clock ratio to a 500 MHz RX lane-group endpoint.
cd ..
mkdir third
cp *.hex tb.sv reader.v power.tcl third/
sed 's/period 5.5/period 6.0/' guarded/stream.sdc > third/stream.sdc
cd third
ln -s ../opt.odb opt.odb
ln -s ../gates.v gates.v
HALF=3000 sh ../gate.sh
