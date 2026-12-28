read_liberty $::env(LIB)
read_db $::env(ENGINE)/opt.odb
read_sdc $::env(ENGINE)/stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
foreach p [get_ports rx*] {
   report_checks -from $p -path_delay min_max -fields {slew capacitance} -digits 7
}
exit
