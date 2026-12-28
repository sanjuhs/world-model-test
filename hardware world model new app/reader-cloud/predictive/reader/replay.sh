#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
rd="$src/../../reduction"
fixed="$rd/fixed"
tx=$1
rx=$2
python3 -B "$fixed/prepare.py" > masks.log
TOP=rx python3 -B "$src/../replay/views.py" > views.log
iverilog -g2012 -s tb -o gate "$tx/gates.v" "$rx/gates.v" "$src/../../digital/front.sv" "$fixed/tb.sv" functional.v
for mode in quiet random quantized; do
   for p in 138 196; do
       tag=${mode}_$p
       vvp ./gate "+mode=$mode" "+period=$p" "+vcd=$tag.raw" > "$tag.check" || { tail -6 "$tag.check"; exit 1; }
       grep '^PASS' "$tag.check"
   done
done
sed -e "s/,'mixed','escapes','maskwalk'//" -e "s/ if period==138 else \[\]//" "$rd/phy/clip.py" > clip.py
python3 -B clip.py .
head -n 137 random.wire > case.wire
head -n 136 random.rom > case.rom
head -n 1 random.mask > case.mask
iverilog -g2012 -s faults -o faults "$tx/gates.v" "$rx/gates.v" "$fixed/faults.sv" functional.v
vvp ./faults > faults.log || { tail -6 faults.log;exit 1; }
grep '^PASS,faults' faults.log
