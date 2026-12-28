#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
head -n 137 random.wire > case.wire
head -n 136 random.rom > case.rom
head -n 1 random.mask > case.mask
iverilog -g2012 -Dfunctional -s faults -o faults ../tx73/ss_opt.v "../$1/ss_opt.v" "$src/../fixed/faults.sv" "$PDK/ics55_LLSC_H7CR.v"
vvp ./faults > faults.log || { tail -6 faults.log;exit 1; }
tail -6 faults.log
