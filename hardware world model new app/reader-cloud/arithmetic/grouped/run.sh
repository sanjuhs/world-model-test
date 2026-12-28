#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
ref=$src/../../stream/clocked
export PDK="${PDK:-${READER_PDK:?provide absolute PDK}}" OR_BIN="${OR_BIN:-openroad}"
root=$(mktemp -d "${TMPDIR:-/tmp}/grouped55.XXXXXXXX")
echo "Build directory $root"
cd "$root"
if [ -z "${FOLD:-}" ];then
    mkdir fold
    (cd fold && sh "$src/../../reduction/join/driver.sh")
    export FOLD="$root/fold/repaired/fix"
fi
run_one() (
    set -eu
    mode=$1
    mkdir "$mode"
    cd "$mode"
    case "$mode" in
        PAIR*) sh "$src/synth.sh" "${mode#PAIR}" fuse ;;
        *) sh "$src/synth.sh" "$mode";;
    esac
    sh "$ref/route.sh" 16
    cd repaired
    sh "$ref/hold.sh"
    cd fix
    sh "$src/tap.sh"
    cd output
    case "$mode" in PAIRRADIX|TABLE) sh "$src/setup.sh";cd setup;;esac
    sh "$src/meter.sh" >meter.log
    if [ "$mode" = PAIRRADIX ];then
        sh "$src/boundary.sh"
        sh "$src/broad.sh"
        cd broad
        sh "$src/integrate.sh"
    fi
)
run_one TABLE & a=$!
run_one BOOTH & b=$!
run_one RADIX & c=$!
wait "$a";wait "$b";wait "$c"
run_one PAIRBOOTH & d=$!
run_one PAIRRADIX & e=$!
wait "$d";wait "$e"
python3 -B "$src/archive.py" "$root"
python3 -B "$src/interface.py" "$root"
sh "$src/verify.sh"
