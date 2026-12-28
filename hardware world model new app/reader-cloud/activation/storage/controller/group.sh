#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev="$here/../../../stream"
cp "$here/group.sdc" feeder.sdc
if [ "${2:-}" = unpacked ]; then
    sed -e 's/1407/1343/g' -e 's/10:0/13:0/g' -e 's/11{/14{/g' -e "s/11'b1/14'b1/g" -e 's/127:0/95:0/g' -e 's/128/96/g' "$here/feeder.v" "$here/group.v" > feeder.v
    cat "$here/../../share.v" "$here/unpacked.v" >> feeder.v
else
    cat "$here/feeder.v" "$here/group.v" "$here/../../share.v" "$here/ring.v" > feeder.v
fi
ln -sf "$PDK"/liberty/*_tt_*lib tt.lib
sed 's/stream/feeder/g;s/-top feeder/-top groupfeed -flatten/' "$prev/synth.ys" > flat.ys
if [ "${1:-}" = icg ]; then
    sed '/^synth -top/a\
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 32
' flat.ys > synth.ys
else
    cp flat.ys synth.ys
fi
sed -e 's/stream/feeder/g' -e 's/link_design feeder/link_design groupfeed/' -e 's/repair_design$/repair_design -slew_margin 45 -cap_margin 25/' "$prev/route.tcl" > route.tcl
yosys -s synth.ys > synth.log 2>&1
if [ -n "${3:-}" ]; then
    python3 -B "$here/split.py" "$3"
    cat >> feeder.sdc <<'SDC'
set_output_delay -clock slow -min -0.60 [get_ports ceb*]
set_output_delay -clock slow -max 2.25 [get_ports x*]
SDC
fi
sed 's/ signed \[/ [/g' mapped.v > synth.v
"$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1 || { tail -12 route.log; exit 1; }
tail -5 route.log
mkdir -p repaired
cd repaired
cp "$here/group.sdc" feeder.sdc
if [ -n "${3:-}" ]; then
    echo 'set_output_delay -clock slow -max 2.25 [get_ports x*]' >> feeder.sdc
fi
echo 'set_max_transition 0.18 [current_design]' >> feeder.sdc
sed 's/stream.sdc/feeder.sdc/' "$prev/repair.tcl" > repair.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -16 repair.log; exit 1; }
grep -E '^Design area|^worst slack' repair.log
