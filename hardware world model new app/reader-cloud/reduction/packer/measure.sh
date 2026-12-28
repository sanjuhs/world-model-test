#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/measure.tcl" .
mkdir -p local
cp "$src/local.tcl" "$HOP/opt.odb" "$HOP/hop.sdc" local/
pids=""
for corner in tt ss ff;do
   set -- "$PDK"/liberty/*_${corner}_*lib
   (
     export LIB=$1
     (cd local && "$OR_BIN" -threads 1 -no_init -exit local.tcl > "$corner.local" 2>&1)
     for load in 100 30 60;do
       FF="$load" "$OR_BIN" -threads 1 -no_init -exit measure.tcl > "$corner.$load.full" 2>&1
     done
   ) &
   pids="$pids $!"
done
status=0
for p in $pids;do wait "$p" || status=1;done
exit "$status"
