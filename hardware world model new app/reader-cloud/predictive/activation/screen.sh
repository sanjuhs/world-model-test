#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export TOP=compact
cp "$src/profile.tcl" "$src/check.tcl" .
corner() (
    export CORNER=$1
    for PROFILE in light base local localguard fasttake linked forward late route guard short medium long raw;do
        export PROFILE
        log=$CORNER.$PROFILE.sta
        "$OR_BIN" -threads 1 -no_init -exit check.tcl > "$log" 2>&1 || { tail -12 "$log";exit 1; }
    done
)
corner TT & a=$!
corner SS & b=$!
corner FF & c=$!
wait "$a"
wait "$b"
wait "$c"
