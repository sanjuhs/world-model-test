#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
sh "$root/test.sh" "$1" "$2" > "$1/check.log"
cd "$1"
cp "$root/power.tcl" .
for corner in tt ss; do
    set -- "$READER_PDK"/liberty/*_${corner}_*lib
    [ "$#" = 1 ]
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$corner.log" 2>&1
    grep -E '^worst slack|^Total |^ACTIVITY ' "$corner.log"
done
