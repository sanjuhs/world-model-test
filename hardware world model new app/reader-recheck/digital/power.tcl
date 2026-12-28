read_liberty $::env(LIB)
read_db opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
check_setup -verbose
report_parasitic_annotation
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_tns -max -digits 6
report_tns -min -digits 6
report_checks -path_delay min_max -sort_by_slack -group_path_count 2 -digits 5
report_check_types -max_slew -max_capacitance -violators -digits 5
foreach activity {random_425 random_640 quantized_425 quantized_640} {
  puts "ACTIVITY $activity"
  read_vcd -scope tb/dut $activity.vcd
  report_activity_annotation
  report_power -digits 8
}
exit
