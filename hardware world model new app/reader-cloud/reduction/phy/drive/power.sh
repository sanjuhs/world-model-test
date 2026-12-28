#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export ENDPOINT=rx RUN="run$1"
sed -e '/^read_sdc reader.sdc$/a\
set bus [get_ports {rx_data* rx_valid rx_start rx_error}]\
set_load [expr {$::env(FF)/1000.}] $bus
' -e 's/ mixed_138 escapes_138 maskwalk_138 mixed_196 escapes_196 maskwalk_196//' "$src/../power.tcl" > loadpower.tcl
for load in 50 100;do
    FF=$load LIB=tt.lib "$OR_BIN" -threads 1 -no_init -exit loadpower.tcl > "tt.$load.power" 2>&1 || { tail -8 "tt.$load.power";exit 1; }
    grep '^Total' "tt.$load.power"|head -3
done
