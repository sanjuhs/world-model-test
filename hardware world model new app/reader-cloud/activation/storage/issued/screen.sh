#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/screen.tcl" .
if [ "${1:-}" = compact ]; then
    cp "$src/../compact/compact.sdc" readpath.sdc
    export SMALL=yes
else
    cp "$src/readpath.sdc" .
    export SMALL=no
fi
run() {
    c=$1
    case $c in
        tt) HOLD=.246 ;;
        ff) HOLD=.187 ;;
        ss) HOLD=.452 ;;
    esac
    export HOLD
    set -- "$PDK"/liberty/*_${c}_*lib
    export LIB="$1"
    scenario() {
        RELAXED=0
        if [ "$1" = forward ]; then RELAXED=1; fi
        export RELAXED
        CE=$2 ADDR=$3 LATE=$4 SLEW=$5 TAKE=$6 POWER=$7 "$OR_BIN" -threads 1 -no_init -exit screen.tcl > "$c.$1.log" 2>&1
    }
    if [ "$SMALL" = yes ]; then
        scenario light 9 9 3.35 0.08 3.5 0
        scenario base 20 20 3.35 0.27 3.5 "${POWER_RUN:-1}"
        scenario forward 20 20 3.4 0.37 4.1 0
        scenario late 20 20 3.4 0.37 4.1 0
        scenario route 50 50 3.4 0.37 4.1 0
        return
    fi
    scenario light 9 90 3.35 0.08 3.5 0
    scenario base 20 170 3.35 0.27 3.5 "${POWER_RUN:-1}"
    scenario forward 20 170 3.4 0.37 4.1 0
    scenario late 20 170 3.4 0.37 4.1 0
    scenario route 50 350 3.4 0.37 4.1 0
}
jobs=""
for corner in tt ss ff; do run "$corner" & jobs="$jobs $!"; done
for pid in $jobs; do wait "$pid"; done
