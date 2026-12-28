#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
cd "$1"
cp "$root/tb.sv" .
python3 "$root/../../reader-prototype/digital/stimulus.py" .
mv correlated.hex quantized.hex
# The library's clock gates use $setuphold delayed signals, which
# Icarus does not drive. Replace the gate only for zero-delay simulation.
sed '/^module ICGX[[:alnum:]]* (/,/^endmodule/d' "$READER_PDK/ics55_LLSC_H7CR.v" > cells.v
for gate in $(awk '/^ ICGX/{print $1}' gates.v | sort -u); do
    echo "module $gate(input CK,E,output ECK);
      reg en; always @(CK or E) if (!CK) en <= E;
      assign ECK = en & CK;
    endmodule" >> cells.v
done
iverilog -g2012 -DRTL -DWIDTH="$2" -s tb -o simrtl tb.sv reader.v
iverilog -g2012 -Dfunctional -DWIDTH="$2" -s tb -o simgate tb.sv gates.v cells.v 2>compile.log
for traffic in random quantized; do
    vvp ./simrtl "+tag=$traffic"
    vvp ./simgate "+tag=$traffic" "+vcd=$traffic.vcd"
done
