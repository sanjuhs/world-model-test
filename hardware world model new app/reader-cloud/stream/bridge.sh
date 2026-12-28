#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d /tmp/stripe55.XXXXXXXX)
echo "Bridge work $work"
cd "$work"
PDK=${READER_PDK:-${TMPDIR:-/tmp}/reader-ics55-v1-cache}
OR_BIN=${OR_BIN:-openroad}
export PDK OR_BIN
python3 "$src/../../reader-prototype/digital/fetch_pdk.py" "$PDK"
python3 -B "$src/stripe.py"
cp "$src/../digital/reader.v" "$src/three.sv" "$src/stream.v" "$src/bridge.v" "$src/bridge.sdc" .
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
sed 's/stream/bridge/g' "$src/synth.ys" > synth.ys
sed -e 's/stream/bridge/g' -e 's/300 300/185 185/' -e 's/296 296.8/181 180.6/' -e 's/repair_design$/repair_design -slew_margin 50 -cap_margin 28/' "$src/route.tcl" > route.tcl
sed -e 's/stream/bridge/g' -e 's@tb/dut@three/cross_clock@g' "$src/power.tcl" > power.tcl
yosys -s synth.ys > synth.log 2>&1
sed 's/ signed \[/ [/g' mapped.v > synth.v
"$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1
tail -5 route.log
cat > repeat.sh <<'REPLAY'
set -eu
iverilog -g2012 -Dfunctional -DPIPELINE -s three -o three three.sv stream.v reader.v gates.v "$PDK/ics55_LLSC_H7CR.v"
for mode in random quantized quiet mixed; do
    vvp ./three "+mode=$mode" +dump > "$mode.check" || { cat "$mode.check"; exit 1; }
    grep '^PASS 3-way' "$mode.check"
done
for corner in tt ss ff; do
    set -- "$PDK"/liberty/*_${corner}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$corner.log" 2>&1
    grep -E 'worst slack|annotated|^vcd|^Total' "$corner.log"
done
REPLAY
sh repeat.sh
mkdir ss_repair
cp *.v *.sv *.act *.expected *.rom power.tcl bridge.sdc repeat.sh ss_repair/
cd ss_repair
sed 's/stream.sdc/bridge.sdc/' "$src/repair.tcl" > repair.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit repair.tcl > repair.log 2>&1
sh repeat.sh
mkdir reset
cp power.tcl reset/
cd reset
ln -s ../opt.odb opt.odb
sed 's/0.85 \[get_ports {rx\* rst_n}\]/0.85 [get_ports rx*]\nset_input_delay -clock fast -max 0.50 [get_ports rst_n]/' ../bridge.sdc > bridge.sdc
for tag in random quantized quiet; do ln -s "../$tag.vcd" "$tag.vcd"; done
for corner in tt ss ff; do
    set -- "$PDK"/liberty/*_${corner}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$corner.log" 2>&1
done
export READER_PDK="$PDK" ENDPOINT=rx
sh "$src/../digital/build.sh" "$work" rx 70
cd "$work/rx"
cp "$src/arrival.tcl" .
for corner in tt ss ff; do
    set -- "$PDK"/liberty/*_${corner}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit arrival.tcl > "$corner.arrival" 2>&1
done
python3 -B "$src/bridge_report.py" "$work" "$work/rx"
if [ -n "${STREAM_GATES:-}" ]; then
    cd "$work"
    iverilog -g2012 -Dfunctional -s three -o joined three.sv reader.v "$STREAM_GATES" gates.v "$PDK/ics55_LLSC_H7CR.v"
    vvp ./joined +mode=mixed +phase=0
    vvp ./joined +mode=mixed +abort
fi
