#!/bin/sh
# Run from a fresh scratch directory to build a single engine.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
case $1 in
    h2|h3|h4) cut=${1#h} ;;
    fused) cut=2f ;;
    *) exit 2 ;;
esac
sh "$src/rtl.sh" "$cut" > rtl.log
sh "$src/basis.sh" "$cut"
sh "$src/synth.sh" "$cut"
sh "$src/route.sh" 16
if [ "$1" = h2 ] || [ "$1" = fused ]; then
    cd repaired/fix
    sh "$src/tap.sh" close
    if [ "$1" = fused ]; then
        cd close
        sh "$src/repair25.sh"
        cd final
        ENGINE="$PWD" sh "$src/../../reduction/fold/arrival.sh"
        sh "$src/chain.sh"
        sh "$src/wide.sh"
    fi
fi
