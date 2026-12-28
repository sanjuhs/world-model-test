#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
a="$here/../.."
python3 -B "$a/generate.py"
cp "$here/attach.svh" .
sed -e '/    share feeder(/,/\.read_en(read_en), \.x(x), \.error(error));/c\
`include "attach.svh"
' -e '/^            \$dumpfile/i\
            begin_req=req;
' -e '/^            \$display("METER /i\
            $display("REQUESTS %0d",req-begin_req);
' "$a/replay.sv" > top.sv
extra=
if [ "${1:-}" = raw ]; then extra=-DUNPACKED; fi
iverilog -g2012 -Dfunctional -DPIPELINE -DMETER $extra -s replay -o tb top.sv gates.v \
   "$a/share.v" "$a/../bridge-eco/bridge.v" "$a/../stream/stream.v" "$a/../digital/reader.v" "$PDK/ics55_LLSC_H7CR.v"
for m in random quantized quiet; do
    vvp tb "+mode=$m" +phase=0 +meter > "$m.check" || { tail -5 "$m.check"; exit 1; }
    grep -E '^METER|^REQUESTS' "$m.check"
done
head -1 "$a/results.csv" > gate.csv
for mode in random quantized mixed escapes; do
    for phase in 0 1 2; do
        vvp tb "+mode=$mode" "+phase=$phase" > log || { tail -5 log; exit 1; }
        grep '^OK,' log >> gate.csv
    done
done
cmp gate.csv "$a/results.csv"
