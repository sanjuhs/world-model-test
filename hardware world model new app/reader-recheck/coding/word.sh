#!/bin/sh
set -eu
SRC=$(CDPATH='' cd "$(dirname "$0")" && pwd)
PDK=${READER_PDK:-${TMPDIR:-/tmp}/reader-ics55-v1-cache}
PDK=$(python3 -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$PDK")
export PDK
OR_BIN=${OR_BIN:-openroad}
python3 "$SRC/../../reader-prototype/digital/fetch_pdk.py" "$PDK"
WORK=$(mktemp -d /tmp/coding.XXXXXXXX)
echo "Temporary directory $WORK"
cd "$WORK"
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
cp "$SRC"/decode.v "$SRC"/tb.sv "$SRC"/energy.tcl .
python3 -B "$SRC/word_vectors.py"
for KIND in 00 01 10 11; do
    export KIND
    yosys -p "read_verilog decode.v; chparam -set PLANES ${KIND%?} -set DBI ${KIND#?} unpack; synth -top unpack -noabc; dfflibmap -liberty tt.lib; abc -liberty tt.lib; clean; stat -liberty tt.lib; write_verilog -noattr -noexpr -nodec -nohex -simple-lhs gates.v" > "$KIND.synth" 2>&1
    iverilog -g2012 -Dfunctional -s tb -o gate tb.sv gates.v "$PDK/ics55_LLSC_H7CR.v"
    tags="random quantized"
    if [ "$KIND" = 00 ]; then tags="$tags random_plane quantized_plane"; fi
    for tag in $tags; do
        vvp ./gate "+file=${KIND}_$tag" > "${KIND}_$tag.check"
        grep 'PASS words=256' "${KIND}_$tag.check"
    done
    "$OR_BIN" -threads 1 -no_init -exit energy.tcl > "$KIND.log" 2>&1
done
python3 "$SRC/word_report.py" "$SRC/decoder.csv"
