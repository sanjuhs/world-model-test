#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$here/feeder.sdc" assess.sdc
cp "$here/measure.tcl" .
jobs=""
for c in tt ss ff; do
  set -- "$PDK"/liberty/*_${c}_*lib
  LIB="$1" "$OR_BIN" -threads 1 -no_init -exit measure.tcl > "$c.log" 2>&1 &
  jobs="$jobs $!"
done
for n in $jobs; do wait "$n"; done
