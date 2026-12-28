read_liberty $::env(LIB)
read_db dot.odb
read_sdc dot.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
report_parasitic_annotation -report_unannotated
check_setup -verbose
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_tns -max -digits 6
report_tns -min -digits 6
report_checks -path_delay min_max -sort_by_slack -fields {capacitance slew fanout input_pin} -group_path_count 1 -digits 5
report_check_types -max_slew -max_capacitance -violators -digits 5
report_design_area
foreach mode {random correlated idle} {
    puts "ACTIVITY $mode"
    read_vcd -scope tb/dut $mode.vcd
    report_activity_annotation
    report_power -digits 8
}
exit
