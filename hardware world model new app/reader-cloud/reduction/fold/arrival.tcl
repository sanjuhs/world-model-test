# Standalone check of the reference tap16 output times at its 5 fF boundary.
read_liberty $::env(LIB)
read_db $::env(ENGINE)/opt.odb
read_sdc $::env(ENGINE)/stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
report_checks -to [get_ports {out* fault commit}] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 100
exit
