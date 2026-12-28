#!/bin/sh
# Separate processes ensure each timing and power run sees a single Liberty.
set -eu
export RC="$1" MODES="random_target random_full correlated_target correlated_full random_idle"
for corner in tt ss ff; do
    set -- "$PDK"/liberty/*_${corner}_*lib
    [ "$#" = 1 ]
    LIB="$1" "$OR_BIN" -threads 2 -no_init -exit analyze.tcl > "${RC}_${corner}.log" 2>&1 &
done
wait
for corner in tt ss ff; do
    log="${RC}_${corner}.log"
    [ "$(grep -c '^Total ' "$log")" = 5 ] || { tail -30 "$log"; exit 1; }
    printf '%s %s\n' "$RC" "$corner"
    grep -E '^worst slack|^Total |^ACTIVITY ' "$log"
done
