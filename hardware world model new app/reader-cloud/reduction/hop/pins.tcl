read_liberty $::env(LIB)
read_db opt.odb
read_sdc hop.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
foreach pin [get_ports ring*] {
    report_checks -from $pin -path_delay min_max -fields {slew capacitance} -digits 7
}
exit
