read_liberty $::env(LIB)
read_db $::env(ENGINE)/opt.odb
read_sdc $::env(ENGINE)/stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
set_input_transition -min 0.025 [get_ports rx*]
set_input_transition -max 0.500 [get_ports rx*]
foreach late {1.500 1.750 2.000} {
    set_input_delay -clock word -max $late [get_ports rx*]
    puts "COST $late"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_check_types -max_slew -max_capacitance -violators
    puts "LIMIT"
    report_checks -from [get_ports rx*] -path_delay min_max -fields {slew capacitance} -digits 6
}
exit
