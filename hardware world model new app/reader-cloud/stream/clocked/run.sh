#!/bin/sh
# Rebuild each variant in fresh scratch. Use the same PDK as ../run.sh.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
PDK=$(CDPATH='' cd "${PDK:?set PDK to the extracted ICsprout55 directory}" && pwd)
OR_BIN=${OR_BIN:-openroad}
export PDK OR_BIN
root=$(mktemp -d /tmp/stream_clocked.XXXXXXXX)
echo "Scratch $root"
cd "$root"
for mode in plain icg deep; do
    mkdir "$mode"
    (cd "$mode" && sh "$src/synth.sh" "$mode")
done
run_one() (
    set -eu
    name=$1
    size=$2
    case "$name" in
        deep*) cp -R deep "$name" ;;
        split*) cp -R icg "$name" ;;
    esac
    cd "$name"
    sh "$src/route.sh" "$size"
    cd repaired
    sh "$src/check.sh"
    if [ "$name" != plain ]; then
        sh "$src/hold.sh"
        cd fix
        sh "$src/take.sh"
    fi
    sh "$src/screen.sh"
    if [ "$name" = deep16 ]; then sh "$src/tap.sh"; fi
)
run_one plain plain & one=$!
run_one split8 8 & two=$!
run_one split16 16 & three=$!
wait "$one"; wait "$two"; wait "$three"
run_one deep8 8 & one=$!
run_one deep16 16 & two=$!
wait "$one"; wait "$two"
python3 -B "$src/results.py" "$root"
python3 -B "$src/test_clocked.py"
