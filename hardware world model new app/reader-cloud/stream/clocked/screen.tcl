read_liberty $::env(LIB)
read_db opt.odb
read_sdc stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
set icgs [get_pins -quiet *_leaf*/E]
puts "GATES [llength $icgs]"
if {[llength $icgs]} {
    foreach check {max min} {
        puts "ENABLE $check"
        report_checks -to $icgs -path_delay $check -sort_by_slack -digits 6 -format end -group_path_count 300
    }
}
puts "PULSE"
report_check_types -min_pulse_width -min_period -clock_gating_setup -clock_gating_hold -violators -digits 6
puts "ENDPULSE"
set_input_delay -clock word -max 3.90 [get_ports x]
set_input_delay -clock word -min 0.10 [get_ports x]
foreach slew {0.025 0.050 0.100 0.200 0.300} {
    puts "LATE $slew"
    set_input_transition $slew [get_ports x]
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    puts "LIMITS"
    report_check_types -max_slew -max_capacitance -violators
    puts "TAKE"
    report_checks -to [get_ports x_take] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 1
    puts "DATA"
    report_checks -from [get_ports x] -path_delay min_max -digits 6 -format end -sort_by_slack
}
exit
