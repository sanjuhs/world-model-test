#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp -R shift_control driven
(
    cd driven
    python3 -B "$src/drive.py"
    cat "$src/bridge.sdc" >> fold.sdc
    sh "$src/route.sh" 20
    cd repaired/fix
    sh "$src/replay.sh" driven > replay.txt || { tail -10 replay.txt; exit 1; }
)
pids=""
for name in shift20 driven; do
    (
        cd "$name/repaired/fix"
        for cap in 100 60 150 200 5; do
            sh "$src/measure.sh" "$name" "$cap" > "$cap.txt" || { tail -10 "$cap.txt"; exit 1; }
        done
    ) &
    pids="$pids $!"
done
status=0
for p in $pids; do wait "$p" || status=1; done
exit "$status"
