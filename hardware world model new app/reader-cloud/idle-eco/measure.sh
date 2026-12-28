#!/bin/sh
set -eu
job() (
    cd "$1/$2"
    ENDPOINT="$2" CASES="$3" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$4.log" 2>&1
)
job "$1" tx "$2" "$3" & a=$!
job "$1" rx "$2" "$3" & b=$!
job "$1" checker "$2" "$3" & c=$!
wait "$a"; wait "$b"; wait "$c"
