#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
fixed=$src/../../fixed
python3 -B "$fixed/prepare.py" > masks.log
iverilog -g2012 -Dfunctional -s tb -o gate ../tx73/ss_opt.v "../$1/ss_opt.v" "$fixed/../../digital/front.sv" "$fixed/tb.sv" "$PDK/ics55_LLSC_H7CR.v"
for p in 138 196;do
    for mode in quiet random quantized;do
        if [ "$p" = 196 ] && [ "$mode" = quiet ];then continue;fi
        tag=${mode}_$p
        vvp ./gate "+mode=$mode" "+period=$p" "+vcd=$tag.raw" > "$tag.check" || { tail -6 "$tag.check"; exit 1; }
    done
done
sed "s/,'mixed','escapes','maskwalk'//" "$src/../clip.py" > clip.py
python3 -B clip.py .
