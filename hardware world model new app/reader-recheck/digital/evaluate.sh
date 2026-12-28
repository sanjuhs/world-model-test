#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
cd "$1"
cp "$root/power.tcl" .
for rate in 1 2 3; do
    python3 "$root/activity.py" "$rate"
    for corner in tt ss; do
        set -- "$READER_PDK"/liberty/*_${corner}_*lib
        [ "$#" = 1 ]
        LIB="$1" RATE="$rate" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "${corner}_$rate.log" 2>&1
        grep -E '^worst slack|^Total |^ACTIVITY ' "${corner}_$rate.log"
    done
done
