read_liberty $::env(LIB)
read_db opt.odb
read_sdc ../stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
delete_clock [all_clocks]
create_clock -name virtual -period 6.0
set_input_delay -clock virtual 0 [get_ports clk]
set_input_transition 0.050 [get_ports clk]
foreach mode {quiet write sparse cycle repeat burst} {
    puts "MODE $mode"
    read_vcd -scope test/dut $mode.vcd
    report_activity_annotation
    report_power -digits 9
}
exit
