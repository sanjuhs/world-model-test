read_liberty $::env(LIB)
read_db opt.odb
read_sdc hop.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
# Use the screened 200 fF ring, 0.2 ns minimum and 2.0 ns maximum.
set_input_transition -min .050 [get_ports ring*]
set_input_delay -clock slot -min .20 [get_ports ring*]
set_input_transition -min .050 [get_ports local*]
set_input_delay -clock slot -min .20 [get_ports local*]
foreach pin [get_ports local*] {
    report_checks -from $pin -path_delay min_max -fields {slew capacitance} -digits 7
}
foreach slew {.25 .40 .60} {
    set_input_transition -max $slew [get_ports local*]
    foreach budget {1.5 2.0 2.5 3.0} {
        set_input_delay -clock slot -max $budget [get_ports local*]
        puts "POINT $budget $slew"
        report_worst_slack -max -digits 6
        report_worst_slack -min -digits 6
        report_checks -from [get_ports local*] -path_delay min_max -fields {slew capacitance} -digits 6
    }
}
exit
