#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export SOURCE="$1"
cp "$here/probe.tcl" .
for c in tt ss ff; do
    # Combined CEB and address hold envelope plus separate 20 ps uncertainty.
    case "$c" in
        tt) hold=.246 ;;
        ss) hold=.452 ;;
        ff) hold=.187 ;;
    esac
    set -- "$PDK"/liberty/*_${c}_*lib
    HOLD=$hold LIB="$1" "$OR_BIN" -threads 1 -no_init -exit probe.tcl > "$c.sta" 2>&1 || { tail -15 "$c.sta"; exit 1; }
    grep -E '^CASE|^worst slack' "$c.sta"
done
