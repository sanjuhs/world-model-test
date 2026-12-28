#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
for i in full split8 split16; do
    (cd "$i"; sh "$src/screen.sh" "$i" > screen.log 2>&1 || { tail -10 screen.log; exit 1; }) &
    pids="$! ${pids:-}"
done
status=0
for p in $pids; do wait "$p" || status=1; done
exit "$status"
