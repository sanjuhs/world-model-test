#!/bin/sh
# Run from the external work directory after routing.
set -eu
iverilog -g2012 -Dfunctional -s tb -o gatesim tb.sv gates.v "$PDK/ics55_LLSC_H7CR.v"
for pair in random_full random_target correlated_full correlated_target random_idle; do
    slots=512
    case "$pair" in *_full) slots=425;; esac
    vvp ./gatesim "+mode=${pair%_*}" "+activity=${pair#*_}" "+slots=$slots" "+vcd=$pair.vcd" > "$pair.log" &
done
wait
for pair in random_full random_target correlated_full correlated_target random_idle; do
    cat "$pair.log"
    grep -q 'PASS mode=' "$pair.log"
done
for mode in random correlated; do
    vvp ./gatesim "+mode=$mode" +activity=target +faults=1 +slots=512
done
