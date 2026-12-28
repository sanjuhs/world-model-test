#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$here/estimate.tcl" "$here/share.sdc" .
run_corner() {
    corner=$1
    set -- "$PDK"/liberty/*_${corner}_*lib
    for point in 5:0.5 2:0.5 8:0.5 15:0.5 8:1.1; do
        LOAD=${point%:*} LATE=${point#*:} LIB="$1" "$OR_BIN" -threads 1 -no_init -exit estimate.tcl > "$corner.${point%:*}.${point#*:}.log" 2>&1
    done
}
pids=""
for c in tt ss ff; do
    run_corner "$c" &
    pids="$pids $!"
done
for pid in $pids; do wait "$pid"; done
