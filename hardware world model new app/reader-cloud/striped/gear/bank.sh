#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
sed '/report_design_area/,$d' "$src/screen.tcl" > bank.tcl
cat >> bank.tcl <<'TCL'
delete_clock [all_clocks]
create_clock -name virtual -period 2.000
set_input_delay -clock virtual 0 [get_ports clk]
set_input_transition 0.050 [get_ports clk]
foreach key {quiet_138 random_138 quantized_138 random_163 quantized_163 random_196 quantized_196} {
    puts "ACTIVITY $key"
    read_vcd -scope tb/dut $key.vcd
    report_power -instances [get_cells *] -digits 9
}
exit
TCL
FF=5 LIB=tt.lib "$OR_BIN" -threads 1 -no_init -exit bank.tcl > bank.log 2>&1 || { tail -10 bank.log;exit 1; }
