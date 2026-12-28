#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
a="$src/../.."
ctl="$src/../controller"
python3 -B "$a/generate.py"
# Use the actual nine-engine take trace, sampled at each consuming edge.
sed '/if(read_en) words <= words+1;/a\
        if(words!=0 || read_en) $display("DRIVE %x",take);
' "$a/replay.sv" > trace.sv
iverilog -g2012 -DPIPELINE -DMETER -s replay -o make_trace trace.sv "$a/share.v" \
    "$a/../bridge-eco/bridge.v" "$a/../stream/stream.v" "$a/../digital/reader.v"
vvp make_trace +mode=random +phase=0 +meter > trace.log
awk '/^DRIVE /{print $2}' trace.log > take.hex
test "$(wc -l < take.hex)" -eq 548
extra=
if [ "${2:-}" = compact ]; then extra=-DCOMPACT; fi
if [ "${1:-}" = rtl ]; then
    cat "$src/readpath.v" "$src/../address/address_seq.v" "$ctl/feeder.v" "$ctl/group.v" "$ctl/ring.v" "$a/share.v" > design.v
    if [ -n "$extra" ]; then
        cat "$src/../compact/compact.v" "$ctl/ring.v" "$a/share.v" > design.v
    fi
    lib=''
else
    cp gates.v design.v
    lib="$PDK/ics55_LLSC_H7CR.v"
fi
if [ ! -f memory.v ]; then cp "$src/../memory.sv" memory.v; fi
iverilog -g2012 -s run $extra -Dfunctional -o run "$src/replay.sv" design.v memory.v $lib
if [ "${1:-}" != rtl ]; then
    iverilog -g2012 -s run $extra -Dfunctional -DMETER -o meter "$src/replay.sv" design.v memory.v $lib
fi
i=0
for label in quiet repeat8 rotate8 repeat14 rotate14 zeros; do
    vvp run "+kind=$i" "+label=$label" > "$label.log" || { tail -4 "$label.log"; exit 1; }
    grep '^FINITE,' "$label.log"
    if [ "${1:-}" != rtl ]; then
        vvp meter "+kind=$i" "+label=$label" +dump > "$label.check" || { tail -4 "$label.check"; exit 1; }
        grep '^WINDOW' "$label.check"
    fi
    i=$((i+1))
done
