read_liberty $::env(LIB)
read_db opt.odb
read_sdc assess.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
# Stress earlier Q changes than output propagation alone would suggest.
set_input_delay -clock slow -min 0.10 [get_ports q*]
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
puts "RULES"
report_check_types -max_slew -max_capacitance -violators
foreach source {q* consume} {
    puts "SOURCE $source"
    report_checks -from [get_ports $source] -path_delay max -fields {slew capacitance} -digits 6
}
foreach dest {data* ceb*} {
    puts "SINK $dest"
    report_checks -to [get_ports $dest] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 100
}
foreach tag {random small zeros quiet} {
    puts "ACTIVITY $tag"
    read_vcd -scope meter/dut $tag.vcd
    report_activity_annotation
    report_power -digits 9
}
