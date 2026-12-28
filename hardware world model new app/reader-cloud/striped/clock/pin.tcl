read_liberty $::env(GEAR)/$::env(CORNER).lib
read_db $::env(GEAR)/ss_opt.odb
read_sdc $::env(GEAR)/reader.sdc
set_load 0.005 [all_outputs]
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
report_checks -to [all_outputs] -path_delay min_max -fields {slew capacitance} -digits 8 -format full_clock_expanded
