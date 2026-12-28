read_liberty $::env(LIB)
read_db opt.odb
read_sdc stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
set_input_transition -min .025 [get_ports rx*]
set_input_transition -max .500 [get_ports rx*]
set_input_transition -min .025 [get_ports x]
set_input_transition -max .300 [get_ports x]
set_input_delay -clock word -min .100 [get_ports x]
set_input_delay -clock word -max 3.900 [get_ports x]
set_output_delay -clock word -max 2.45 [get_ports x_take]
foreach late {1.350 1.400 1.500 1.750 2.000} {
    set_input_delay -clock word -max $late [get_ports rx*]
    puts "LATE $late"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_check_types -max_slew -max_capacitance -clock_gating_setup -clock_gating_hold -min_pulse_width -min_period -violators
    puts INPUTS
    report_checks -from [get_ports rx*] -path_delay min_max -fields {slew capacitance} -digits 6
    puts OUTPUTS
    report_checks -to [all_outputs] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 100
}
exit
