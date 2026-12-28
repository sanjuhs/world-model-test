#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/group.sdc" screen.sdc
cp "$src/joint.tcl" .
run() {
    c=$1
    # Round up independent read hold maxima at 8 to 400 ps pin slew.
    case $c in
        tt) HOLD=.246 ;;
        ff) HOLD=.187 ;;
        ss) HOLD=.452 ;;
    esac
    export HOLD
    set -- "$PDK"/liberty/*_${c}_*lib
    for s in 20:0.08:3.0 9:0.014:3.0 15:0.08:3.9; do
        rem=${s#*:}
        EARLY=${rem%:*} LATEST=${rem#*:} CE_LOAD=${s%%:*} LIB="$1" "$OR_BIN" -threads 1 -no_init -exit joint.tcl > "$c.${s%%:*}.corner.log" 2>&1
    done
}
jobs=""
for corner in ss tt ff; do run "$corner" & jobs="$jobs $!"; done
for n in $jobs; do wait "$n"; done
