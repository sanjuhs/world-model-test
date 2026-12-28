read_liberty $::env(LIB)
read_db opt.odb
read_sdc packer.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
set_load [expr {$::env(FF)/1000.}] [all_outputs]
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
foreach budget {1.5 2.0 2.5 3.0} {
   set_output_delay -clock slot -max [expr {6.0-$budget}] [all_outputs]
   set load $::env(FF)
   puts "POINT $budget $load"
   report_worst_slack -max -digits 6
   report_worst_slack -min -digits 6
   puts RULES
   report_check_types -max_slew -max_capacitance -violators
   puts PORTS
   report_checks -to [all_outputs] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 100
   puts CRITICAL
   report_checks -path_delay min_max -fields {slew capacitance} -digits 6
}
delete_clock [all_clocks]
create_clock -name virtual -period 6.0
set_input_delay -clock virtual 0 [get_ports clk]
set_input_transition .050 [get_ports clk]
foreach mode {quiet random aligned late small zeros} {
    puts "ACTIVITY $mode"
    read_vcd -scope tb/dut $mode.vcd
    report_activity_annotation
    report_power -digits 9
}
exit
