read_liberty $::env(LIB)
read_db $::env(SCREEN)/opt.odb
read_sdc $::env(SCREEN)/screen.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
set_output_delay -clock slow -min [expr {-$::env(HOLD)}] [get_ports ceb*]
estimate_parasitics -global_routing
foreach scenario {reference two_sides detour two_sides_slow detour_slow} {
    set late $::env(${scenario}_late)
    set slew $::env(${scenario}_slew)
    set_input_delay -clock slow -max $late [get_ports q*]
    set_input_transition -max $slew [get_ports q*]
    puts "CASE $scenario"
    report_worst_slack -max -digits 6
    report_check_types -max_capacitance -max_slew -violators
    report_checks -from [get_ports q*] -path_delay max -digits 6 -fields {slew capacitance}
}
exit
