#!/bin/sh
# External 55 nm libraries and the tapped engine database never enter git.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export PDK=${PDK:?absolute path to ICsprout55 files}
export ENGINE=${ENGINE:?absolute path to tap16 output directory}
export OR_BIN=${OR_BIN:-openroad}
root=$(mktemp -d /tmp/hwm-handoff.XXXXXXXX)
echo "Scratch $root"
cd "$root"
sh "$src/pins.sh"
sh "$src/chain.sh" engine
build_one() (
    set -eu
    mode=$1
    n=$2
    name="$mode$n"
    mkdir "$name"
    cd "$name"
    sh "$src/build.sh" "$mode" "$n" > prior.log
    cd repaired
    sh "$src/run_gate.sh" > replay.log
    sh "$src/envelope.sh"
    if [ "$mode" = loaded ]; then sh "$src/chain.sh" chain; fi
    case "$name" in
        both16|loaded16|loaded24) sh "$src/sample.sh" > frames.log ;;
    esac
)
build_one fast 16 & a=$!
build_one both 8 & b=$!
build_one both 12 & c=$!
wait "$a";wait "$b";wait "$c"
build_one both 16 & a=$!
build_one both 24 & b=$!
build_one loaded 8 & c=$!
wait "$a";wait "$b";wait "$c"
build_one loaded 12 & a=$!
build_one loaded 16 & b=$!
build_one loaded 24 & c=$!
wait "$a";wait "$b";wait "$c"
cp "$src/rc.tcl" loaded16/repaired/
(cd loaded16/repaired; set -- "$PDK"/liberty/*_tt_*lib; LIB="$1" "$OR_BIN" -threads 1 -no_init -exit rc.tcl > rc.log; test "$(grep -Ec "^ clkload[0-9]+/Y$" rc.log)" -eq 10)
python3 -B "$src/collect.py" "$root"
python3 -B "$src/price_handoff.py"
(cd "$src" && python3 -B -m unittest -v test_handoff)
