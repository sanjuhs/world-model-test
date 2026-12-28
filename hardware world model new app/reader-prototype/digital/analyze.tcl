read_liberty $::env(LIB)
read_db opt.odb
read_sdc reader.sdc
if {$::env(RC) eq "global"} {
  set_wire_rc -clock -layer MET4
  set_wire_rc -signal -layer MET3
  estimate_parasitics -global_routing
} else {
  read_spef length.spef
}
set_propagated_clock [all_clocks]
report_units
report_parasitic_annotation -report_unannotated
check_setup -verbose
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_tns -max -digits 6
report_tns -min -digits 6
report_checks -path_delay min_max -sort_by_slack -fields {capacitance slew fanout input_pin} -group_path_count 2 -digits 5
report_checks -to [get_ports tx_data*] -path_delay min_max -sort_by_slack -group_path_count 1 -digits 5
report_checks -to [get_ports tx_clk] -path_delay min_max -sort_by_slack -group_path_count 1 -digits 5
report_check_types -max_slew -max_capacitance -violators -digits 5
foreach mode $::env(MODES) {
  puts "ACTIVITY $mode"
  read_vcd -scope tb/dut $mode.vcd
  report_activity_annotation
  report_power -digits 8
}
exit
