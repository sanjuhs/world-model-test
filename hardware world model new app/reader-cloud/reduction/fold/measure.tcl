read_liberty $::env(LIB)
read_db opt.odb
read_sdc fold.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
puts RULES
report_check_types -max_slew -max_capacitance -clock_gating_setup -clock_gating_hold -min_period -min_pulse_width -violators
puts PORTS
report_checks -to [all_outputs] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 100
puts CRITICAL
report_checks -path_delay min_max -fields {slew capacitance} -digits 6
if {[info exists ::env(SCREEN_ONLY)]} {exit}
foreach method {default vcd_clock} {
    if {$method=="vcd_clock"} {
        delete_clock [all_clocks]
        create_clock -name virtual -period 6.0
        set_input_delay -clock virtual 0 [get_ports clk]
        set_input_transition .050 [get_ports clk]
    }
    puts "METHOD $method"
    foreach pattern {quiet random quantized} {
        puts "ACTIVITY $pattern"
        read_vcd -scope tb/dut $pattern.vcd
        report_activity_annotation
        report_power -digits 9
    }
}
exit
