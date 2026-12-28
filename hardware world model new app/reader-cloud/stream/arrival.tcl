# Run inside the sibling digital RX build directory.
read_liberty $::env(LIB)
read_db ss_opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
report_checks -to [all_outputs] -path_delay min_max -sort_by_slack -group_path_count 1 -digits 6
exit
