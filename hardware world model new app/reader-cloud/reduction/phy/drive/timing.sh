#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export ENDPOINT=rx
sed '/^read_sdc reader.sdc$/a\
set bus [get_ports {rx_data* rx_valid rx_start rx_error}]\
set_output_delay -clock core -max 0.900 $bus\
set_load [expr {$::env(FF)/1000.}] $bus
' "$src/../timing.tcl" > loaded.tcl
for c in ss tt ff;do
    for load in 50 100;do
        FF=$load LIB="$c.lib" "$OR_BIN" -threads 1 -no_init -exit loaded.tcl > "$c.$load.sta" 2>&1 || { tail -8 "$c.$load.sta";exit 1; }
        echo "$PWD $c $load"
        grep '^worst slack' "$c.$load.sta"|head -2
    done
done
