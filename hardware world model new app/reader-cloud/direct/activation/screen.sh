#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/screen.tcl" .
for c in tt ss ff;do
    case "$c" in
        tt) HOLD=0.250 ;;
        ss) HOLD=0.500 ;;
        ff) HOLD=0.190 ;;
    esac
    export HOLD
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit screen.tcl > "$c.screen" 2>&1 || { tail -12 "$c.screen";exit 1; }
    echo "$c"
    grep -E 'worst slack|^Design area|Found.*unannotated' "$c.screen"
done
