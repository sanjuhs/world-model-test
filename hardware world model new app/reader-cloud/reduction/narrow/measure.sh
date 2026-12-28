#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
profile=${2:-window}
mkdir "$profile"
cd "$profile"
ln -s ../opt.odb .
for f in ../*.vcd; do ln -s "$f" .; done
if [ "$profile" != window ]; then
    cp "$src/../fold/fold.sdc" .
    sed "s/set_load .100 /set_load .$(printf '%03d' "$profile") /" "$src/bridge.sdc" >> fold.sdc
else
    cp ../fold.sdc .
    sed -n '/^set_input_delay.*in_commit/,/^set_input_transition.*in_fault/p' "$src/../fold/window.sh" >> fold.sdc
    if [ "$1" != full ]; then
        echo 'set_input_transition -max 0.25 [get_ports in_base*]' >> fold.sdc
    fi
fi
sed 's/{quiet random quantized}/{quiet random quantized varied}/' "$src/../fold/measure.tcl" > measure.tcl
for c in tt ss ff; do
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit measure.tcl > "$c.log" 2>&1 || { tail -20 "$c.log"; exit 1; }
    grep -E '^worst slack|^Total|VIOLATED' "$c.log" |tail -15
done
