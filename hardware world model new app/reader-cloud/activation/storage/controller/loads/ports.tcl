read_liberty $::env(LIB)
read_db $::env(SCREEN)/opt.odb
read_sdc $::env(SCREEN)/screen.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
write_def ports.def
# Many routes reach the same destination register. Retain all start ports.
report_checks -from [get_ports q*] -path_delay min_max -fields {slew capacitance} \
  -digits 7 -group_path_count 50000 -endpoint_path_count 128 -unique_paths_to_endpoint
exit
