#!/bin/sh
set -eu
for mode in mixed random quantized; do
    for phase in 0 1 2; do
        vvp ./three "+mode=$mode" "+phase=$phase" > "$mode.$phase.log" || { cat "$mode.$phase.log"; exit 1; }
        grep '^PASS 3-way' "$mode.$phase.log"
    done
done
vvp ./three +mode=mixed +abort > abort.log || { cat abort.log; exit 1; }
grep '^PASS 3-way abort' abort.log
