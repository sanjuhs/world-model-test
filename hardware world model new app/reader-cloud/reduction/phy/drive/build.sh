#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev=$src/../../../digital
export READER_PDK=$PDK ENDPOINT=rx SIDE=$2
cp "$src/../../fixed/reader.v" "$prev/route.tcl" "$prev/ss_opt.tcl" .
cat "$prev/reader.sdc" "$src/load.sdc" > reader.sdc
sed 's/ENDPOINT/rx/' "$prev/synth.ys" > synth.ys
for c in tt ss ff;do ln -s "$PDK"/liberty/*_${c}_*lib "$c.lib";done
if [ "${3:-}" ];then
    sed -e 's/-buf_list {BUFX4H7R BUFX8H7R BUFX12H7R} -root_buf BUFX8H7R/-buf_list {BUFX12H7R BUFX16H7R} -root_buf BUFX16H7R/' \
        -e "s/-sink_clustering_size 16/-sink_clustering_size $3/" route.tcl > shallow.tcl
    mv shallow.tcl route.tcl
    echo 'set_output_delay -clock core -max 1.030 $bus' >> reader.sdc
fi
yosys -s synth.ys > synth.log 2>&1 || { tail -10 synth.log;exit 1; }
python3 -B "$src/size.py" "$1"
"$OR_BIN" -threads 1 -no_init -exit route.tcl > route.log 2>&1 || { tail -8 route.log;exit 1; }
LIB=ss.lib "$OR_BIN" -threads 1 -no_init -exit ss_opt.tcl > repair.log 2>&1 || { tail -10 repair.log;exit 1; }
echo "$1 $2"
grep -E '^Design area|^worst slack' repair.log
