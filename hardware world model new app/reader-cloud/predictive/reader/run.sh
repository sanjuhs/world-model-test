#!/bin/sh
set -eu
: "${ASAP:?set ASAP to library cache}" "${BRIDGE:?set BRIDGE to local bridge directory}"
export OR_BIN=${OR_BIN:-openroad}
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$(mktemp -d "${TMPDIR:-/tmp}/reader7.XXXXXXXX")
echo "Scratch $root"
cd "$root"
finish_batch() {
    code=0
    for pid in $pids; do wait "$pid" || code=1; done
    pids=""
    if [ "$code" != 0 ]; then echo "See logs in $root"; exit 1; fi
}
pids=""
mkdir bridge
(cd bridge && sh "$src/bridge.sh") &
pids=$!
for name in tx txbuf base parity both; do
    mkdir "$name"
    (cd "$name"; sh "$src/build.sh" "$name" > build.log 2>&1) &
    pids="$pids $!"
done
finish_batch
for name in base parity both txbuf; do
    tx=tx
    rx=$name
    if [ "$name" = txbuf ]; then tx=txbuf; rx=both; fi
    mkdir "check_$name"
    (cd "check_$name"; sh "$src/replay.sh" "../$tx" "../$rx" > replay.log 2>&1) &
    pids="$pids $!"
done
finish_batch
for name in tx txbuf base parity both; do
    (cd "$name"
     sh "$src/meter.sh" "$name" > meter.log 2>&1
     case "$name" in base|parity|both) sh "$src/guard.sh" ;; esac) &
    pids="$pids $!"
done
finish_batch
python3 -B "$src/extract.py" "$root"
python3 -B "$src/activity.py" "$root"
python3 -B "$src/summary.py" "$root"
python3 -B "$src/test_reader.py"
