#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export ENDPOINT="$2"
cd "$1/$2"
cp "$root/ports.tcl" .
for corner in tt ss; do
  LIB="$corner.lib" "$OR_BIN" -threads 1 -no_init -exit ports.tcl > "ports_$corner.log" 2>&1
done
