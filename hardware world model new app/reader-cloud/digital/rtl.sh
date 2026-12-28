#!/bin/sh
# No PDK, no Python dependencies. Run in this directory or by absolute path.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/quarter-rtl.XXXXXX")
trap 'rm -f "$work/test"; rmdir "$work"' EXIT
cd "$root"
iverilog -g2012 -s tb -o "$work/test" reader.v front.sv tb.sv
vvp "$work/test" +mode=stress
for pattern in random quantized; do
    for target in 0 1; do vvp "$work/test" "+mode=$pattern" "+target=$target"; done
done
