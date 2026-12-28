#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
drive="$src/../reduction/phy/drive"
digital="$src/../digital"
export READER_PDK=$PDK ENDPOINT=rx SIDE=$3
kind=$1
size=$2
buf=$4
python3 -B "$src/transform.py" rtl "$kind"
cp "$digital/ss_opt.tcl" .
cat "$digital/reader.sdc" "$drive/load.sdc" > reader.sdc
echo 'set_output_delay -clock core -max 1.030 $bus' >> reader.sdc
sed -e 's/-buf_list {BUFX4H7R BUFX8H7R BUFX12H7R} -root_buf BUFX8H7R/-buf_list {BUFX12H7R BUFX16H7R} -root_buf BUFX16H7R/' \
    -e 's/-sink_clustering_size 16/-sink_clustering_size 24/' "$digital/route.tcl" > route.tcl
sed -e 's/ENDPOINT/rx/' -e '/^synth -top/a\
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 64
' "$digital/synth.ys" > synth.ys
for c in tt ss ff;do ln -s "$PDK"/liberty/*_${c}_*lib "$c.lib";done
yosys -s synth.ys > synth.log 2>&1 || { tail -14 synth.log;exit 1; }
python3 -B "$drive/size.py" "$buf"
python3 -B "$src/transform.py" "$kind" "$size"
"$OR_BIN" -threads 1 -no_init -exit route.tcl > route.log 2>&1 || { tail -10 route.log;exit 1; }
LIB=ss.lib "$OR_BIN" -threads 1 -no_init -exit ss_opt.tcl > repair.log 2>&1 || { tail -10 repair.log;exit 1; }
grep -E '^Design area|^worst slack' repair.log
