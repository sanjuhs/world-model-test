#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
for i in 12 16 20; do
    (cp -R shift_control "shift$i"; cd "shift$i"; sh "$src/route.sh" "$i" > layout.log 2>&1 || { tail -10 layout.log; exit 1; }
    sh "$src/screen.sh" "shift$i" > screen.log 2>&1 || { tail -10 screen.log; exit 1; }) &
    pids="$! ${pids:-}"
done
status=0
for p in $pids; do wait "$p" || status=1; done
exit "$status"
