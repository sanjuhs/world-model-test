#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
db=$1
pids=""
for c in tt ss ff;do
  (
    set -- "$PDK"/liberty/*_${c}_*lib
    export LIB=$1
    for load in ${LOADS:-100 60 5 150 200};do
       mkdir "$c.$load"
       (
          cd "$c.$load"
          ln -s "$db/opt.odb" .
          for mode in quiet random quantized;do ln -s "$db/$mode.vcd" .;done
          cp "$src/../fold/fold.sdc" .
          sed "s/set_load .100 /set_load .$(printf '%03d' "$load") /" "$src/bridge.sdc" >> fold.sdc
          sed 's/{default vcd_clock}/{vcd_clock}/' "$src/../fold/measure.tcl" > measure.tcl
          "$OR_BIN" -threads 1 -no_init -exit measure.tcl > log 2>&1 || { tail -4 log;exit 1; }
          echo "$c $load"
          grep -E '^worst|^Total' log|head -4
       )
    done
  ) &
  pids="$pids $!"
done
status=0
for pid in $pids;do wait "$pid" || status=1;done
exit $status
