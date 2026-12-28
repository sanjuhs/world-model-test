read_liberty $::env(LIB)
read_db opt.odb
read_sdc stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
report_parasitic_annotation
report_design_area
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_checks -path_delay min_max -sort_by_slack -fields {capacitance slew fanout input_pin} -group_path_count 1 -digits 5
puts "DESIGN_RULES"
report_check_types -max_slew -max_capacitance -violators
foreach tag {random quantized quiet} {
    puts "ACTIVITY $tag"
    read_vcd -scope tb/dut $tag.vcd
    report_activity_annotation
    report_power -digits 9
}
exit
