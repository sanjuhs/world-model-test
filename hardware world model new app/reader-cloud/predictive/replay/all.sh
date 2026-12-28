#!/bin/sh
# Reuse the mapped and routed netlists created by the physical runs.
set -eu
: "${ASAP:?set ASAP to external library and mapping root}" "${ROUTES:?set ROUTES to layout scratch root}"
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$(mktemp -d "${TMPDIR:-/tmp}/predictive-replay.XXXXXXXX")
echo "Scratch $root"
for layout in replays routed local; do
    pids=""
    for top in stream fold packer bridge; do
        case "$layout" in
            replays) net="$ASAP/net/$top/mapped.v";;
            routed) net="$ROUTES/$top/gates.v";;
            local)
                if [ "$top" = stream ]; then continue; fi
                net="$ROUTES/$top/local/gates.v";;
        esac
        mkdir -p "$root/$layout/$top"
        (cd "$root/$layout/$top"
         TOP="$top" NETLIST="$net" sh "$src/run.sh" > witness.log 2>&1 || { tail -10 witness.log; exit 1; }) &
        pids="$pids $!"
    done
    rc=0
    for pid in $pids;do wait "$pid" || rc=1;done
    [ "$rc" -eq 0 ] || exit "$rc"
done
mkdir "$root/race" "$root/local_race"
python3 -B "$src/variations.py" "$root/replays/packer" "$root/routed/packer" "$ROUTES/packer/gates.v" "$root/race"
python3 -B "$src/variations.py" "$root/replays/packer" "$root/local/packer" "$ROUTES/packer/local/gates.v" "$root/local_race"
python3 -B "$src/collect.py" "$root"
python3 -B "$src/test_replay.py"
