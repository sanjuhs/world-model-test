read_liberty $::env(LIB)
read_db ss_opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
check_setup -verbose
report_parasitic_annotation
report_design_area
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_checks -path_delay min_max -digits 6
report_check_types -max_slew -max_capacitance -violators
foreach tag {random_0 random_1 quantized_0 quantized_1} {
    puts "ACTIVITY $tag"
    read_vcd -scope tb/dut $tag.vcd
    report_activity_annotation
    report_power -digits 8
}
exit
