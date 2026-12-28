#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
cd "$1"
cp "$root/io.tcl" .
for corner in tt ss; do
    set -- "$READER_PDK"/liberty/*_${corner}_*lib
    LIB="$1" RATE=1 "$OR_BIN" -threads 1 -no_init -exit io.tcl > "io_$corner.log" 2>&1
done
