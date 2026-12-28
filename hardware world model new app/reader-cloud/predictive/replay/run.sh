#!/bin/sh
# TOP, NETLIST and ASAP required. Run inside a fresh external scratch directory.
set -eu
: "${TOP:?set TOP}" "${NETLIST:?set NETLIST to absolute Verilog path}" "${ASAP:?set ASAP root}"
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
base="$src/../.."
rd="$base/reduction"
export PYTHONDONTWRITEBYTECODE=1
python3 -B "$src/views.py" > models.log
case "$TOP" in
    stream)
        python3 -B "$base/stream/vectors.py" --pipelined > vectors.log
        set -- -s tb -Ptb.HALF=3000 "$base/stream/tb.sv" "$base/digital/reader.v"
        ;;
    fold)
        python3 -B "$rd/fold/cases.py"
        set -- -s tb -DPIPELINE "$rd/fold/tb.sv" "$base/digital/reader.v" "$base/stream/stream.v"
        ;;
    packer)
        set -- -s tb "$rd/packer/tb.sv"
        ;;
    bridge)
        python3 -B "$rd/fixed/prepare.py" > prepare.log
        set -- -s pace pace.sv "$rd/fixed/reader.v"
        ;;
    *) exit 2 ;;
esac
iverilog -g2012 -o sim "$@" "$NETLIST" functional.v > compile.log 2>&1 || { head -10 compile.log; exit 1; }
run_sim() {
    name=$1
    shift
    vvp ./sim "$@" > "$name.log" 2>&1 || { tail -6 "$name.log"; exit 1; }
    grep -E '^PASS|^VCD cycles|^ACTIVITY' "$name.log"
}
case "$TOP" in
    stream|fold)
        for mode in random quantized quiet; do run_sim "$mode.activity" "+mode=$mode" +dump; done
        names='random quantized quiet edge stall1 stall2 stall3 abort bad_scale silent_flip'
        if [ "$TOP" = fold ]; then names=$(tail -n +2 cases.csv | cut -d, -f1); fi
        for name in $names; do run_sim "$name.test" "+mode=$name"; done
        ;;
    packer)
        for name in random quiet test aligned late small zeros; do run_sim "$name.test" "+mode=$name" +dump; done
        ;;
    bridge)
        for tag in random quantized quiet random_138 quantized_138; do
            mode=${tag%_138}
            set -- +period=196
            if [ "$tag" != "$mode" ]; then set -- +period=138; fi
            if [ "$tag" = quiet ]; then mode=random; set -- "$@" +quiet; fi
            run_sim "$tag.test" "+mode=$mode" "$@" +phase=0 "+vcd=$tag.long"
            awk '/^\$dumpoff/{exit} {print}' "$tag.long" > "$tag.vcd"
            rm "$tag.long"
        done
        ;;
esac
python3 -B "$src/count.py"
if [ "$TOP" = packer ] && grep -q 'clknet_.*07832_leaf2' "$NETLIST"; then
    python3 -B "$src/probe.py"
fi
