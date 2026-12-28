#!/bin/sh
set -eu
sed -e 's/-period 1.000/-period 2.000/g' -e 's/-min 0.40 /-min 0.90 /' \
    -e 's/-max 0.60 /-max 1.10 /' -e 's/-max 0.55 /-max 1.05 /' reader.sdc > half.sdc
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit derate.tcl > slow_500.log 2>&1
grep '^worst slack' slow_500.log
