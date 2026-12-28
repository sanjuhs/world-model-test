read_liberty $::env(LIB)
read_db opt.odb
read_sdc hop.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
set_input_transition -min .050 [get_ports ring*]
foreach early {0.10 0.20 0.30} {
    set_input_delay -clock slot -min $early [get_ports ring*]
    puts "EARLY $early"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_checks -path_delay min -fields {slew capacitance} -digits 6
    report_checks -from [get_ports ring*] -path_delay min -fields {slew capacitance} -digits 6
}
exit
