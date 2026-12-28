#!/bin/sh
set -eu
: "${PDK:?Set absolute path to ICsprout55 cache}" "${OR_BIN:?Set absolute path to OpenROAD}"
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$(mktemp -d "${TMPDIR:-/tmp}/tree55.XXXXXXXX")
echo "Scratch $root"
cd "$root"
pids=""
for v in h2 h3 h4 fused; do
    mkdir "$v"
    (cd "$v"; sh "$src/build.sh" "$v" > build.log 2>&1 || { tail -10 build.log; exit 1; }) &
    pids="$pids $!"
done
status=0
for pid in $pids; do wait "$pid" || status=1; done
[ "$status" -eq 0 ] || exit "$status"
python3 -B "$src/extract.py" "$root"
if [ -z "${TAP16:-}" ]; then
    mkdir tap16
    base="$src/../../stream/clocked"
    (cd tap16
     sh "$base/synth.sh" deep
     sh "$base/route.sh" 16
     cd repaired
     sh "$base/hold.sh"
     cd fix
     sh "$base/tap.sh")
    TAP16="$root/tap16/repaired/fix/output"
fi
sh "$src/slew.sh" "$root" "$TAP16"
python3 -B "$src/extract_slew.py" "$root"
python3 -B "$src/test_tree.py"
