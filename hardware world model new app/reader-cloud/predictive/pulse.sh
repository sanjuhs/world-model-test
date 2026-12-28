#!/bin/sh
# Run from the same replay scratch directory as meter.sh. Keep raw waveforms intact.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$1
export TOP=packer CORNER=TT
for sub in routed local; do
    case "$sub" in
        routed) unset SHORT; race=race; DESIGN="$root/packer"; LOAD=75;;
        local) SHORT=1; export SHORT; race=local_race; DESIGN="$root/packer/local"; LOAD=30;;
    esac
    export LOAD DESIGN
    for tag in enable flop; do
        dir="$PWD/pulse/$sub/$tag"
        mkdir -p "$dir"
        (
            ln -sf "$PWD/$sub/packer/quiet.vcd" "$dir/quiet.vcd"
            ln -sf "$PWD/$race/$tag/random.vcd" "$dir/random.vcd"
            cd "$dir"
            export REPLAY="$dir"
            cp "$src/meter.tcl" .
            "${OR_BIN:-openroad}" -threads 1 -no_init -exit meter.tcl > "packer.TT.$LOAD.rpt" 2>&1
        )
    done
done
