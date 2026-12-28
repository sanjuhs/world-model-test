read_liberty $::env(LIB)
read_db opt.odb
read_sdc packer.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
set_input_transition -max .471 [get_ports in_*]
set_input_delay -clock slot -max 2.50 [get_ports in_*]
report_checks -from [get_ports in_*] -path_delay min_max -fields {slew capacitance} -digits 7 -group_path_count 20000 -endpoint_path_count 16 -unique_paths_to_endpoint
exit
