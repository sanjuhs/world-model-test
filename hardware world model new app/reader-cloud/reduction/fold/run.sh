#!/bin/sh
# The optional paired stimulus uses the externally built tap16 stream engine.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
PDK=$(CDPATH='' cd "${PDK:?set PDK to the external extracted ICsprout55 cache}" && pwd)
ENGINE=$(CDPATH='' cd "${ENGINE:?set ENGINE to the external deep16/repaired/fix/output directory}" && pwd)
OR_BIN=${OR_BIN:-openroad}
export ENGINE PDK OR_BIN
root=$(mktemp -d /tmp/fold55.XXXXXXXX)
echo "Scratch $root"
cd "$root"
mkdir rtl plain gated
(cd rtl && sh "$src/replay.sh")
sh "$src/arrival.sh"
(cd plain && sh "$src/synth.sh" plain)
(cd gated && sh "$src/synth.sh" gated)
cp -R gated split8
cp -R gated split16
run_fold_build() (
    set -eu
    cd "$1"
    sh "$src/layout.sh" "${1#split}"
    cd repaired
    SCREEN_ONLY=1 sh "$src/measure.sh" > before.txt
    cd fix
    sh "$src/replay.sh" gates > replay.txt
    sh "$src/measure.sh" > power.txt
    sh "$src/window.sh"
    if [ "$1" = split16 ]; then sh "$src/paired.sh"; fi
)
run_fold_build plain & a=$!
run_fold_build split8 & b=$!
run_fold_build split16 & c=$!
wait "$a"; wait "$b"; wait "$c"
python3 -B "$src/results.py" "$root"
python3 -B "$src/test_fold.py"
