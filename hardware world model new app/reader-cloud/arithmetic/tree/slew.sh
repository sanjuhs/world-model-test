#!/bin/sh
# Argument 1 is this study's scratch root, 2 is the separate tap16 output.
set -eu
root=$(CDPATH='' cd "$1" && pwd)
tap=$(CDPATH='' cd "$2" && pwd)
final="$root/fused/repaired/fix/close/final"
set -- "$PDK"/liberty/*_tt_*lib
export LIB=$1
mkdir "$root/slew"
for mode in tap16 final wide; do
    case $mode in
        tap16) db="$tap" ;;
        final) db="$final" ;;
        wide) db="$final/wide" ;;
    esac
    for point in 050:050 150:100 250:150 410:250 500:300; do
        rx=${point%:*}
        x=${point#*:}
        dest="$root/slew/$mode.$rx"
        mkdir "$dest"
        (
            cd "$dest"
            ln -s "$db"/opt.odb "$db"/*.check "$db"/*.vcd "$db"/*.vcdlog .
            cp "$db"/stream.sdc .
            cat >> stream.sdc <<SDC
set_input_delay -clock word -max 3.900 [get_ports x]
set_input_transition 0.$rx [get_ports rx*]
set_input_transition 0.$x [get_ports x]
SDC
            cp "$db"/edges/edges.tcl .
            "$OR_BIN" -threads 1 -no_init -exit edges.tcl > tt.log 2>&1 || { tail -8 tt.log; exit 1; }
            echo "$mode $rx $x"
            grep '^Total' tt.log|head -1
        )
    done
done
