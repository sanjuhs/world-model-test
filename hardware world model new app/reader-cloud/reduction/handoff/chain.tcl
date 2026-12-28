read_liberty $::env(LIB)
read_db opt.odb
read_sdc bridge.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
set_input_transition -min 0.025 [get_ports rx*]
set_input_transition -max 0.250 [get_ports rx*]
puts "INLETS"
foreach p [get_ports rx*] {
    report_checks -from $p -path_delay min_max -fields {slew capacitance} -digits 7
}
puts "OUTLETS"
foreach p [all_outputs] {
    report_checks -to $p -path_delay min_max -fields {slew capacitance} -digits 7
}
foreach late {1.050 1.100 1.200 1.250} {
    set_input_delay -clock fast -max $late [get_ports rx*]
    puts "COST $late"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_check_types -max_slew -max_capacitance -violators
    puts "LIMIT"
    report_checks -from [get_ports rx*] -path_delay min_max -fields {slew capacitance} -digits 6
}
exit
