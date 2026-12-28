#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir local
cd local
cp ../opt.odb original.odb
cp ../block.sdc "$src/local.tcl" .
case "$TOP" in
    bridge) echo 'set_load 45 [all_outputs]' >>block.sdc ;;
    packer) cat >> block.sdc <<'EOT'
set_input_transition -max 250 [get_ports in_*]
set_load 30 [all_outputs]
EOT
    ;;
    fold) cat >> block.sdc <<'EOT'
set_load 30 [get_ports out_valid]
for {set i 0} {$i<60} {incr i} {
    set_load 30 [get_ports [format {out_value[%d]} $i]]
}
EOT
    ;;
    *) exit 2;;
esac
sed -e 's/set tests {300 250 200 160}/set tests {250}/' "$src/screen.tcl" > screen.tcl
"$OR_BIN" -threads 2 -no_init -exit local.tcl > fixFF.log 2>&1 || { tail -12 fixFF.log;exit 1; }
for C in TT SS FF;do
    CORNER=$C "$OR_BIN" -threads 1 -no_init -exit screen.tcl > "$C.report" 2>&1 || { tail -10 "$C.report";exit 1; }
done
