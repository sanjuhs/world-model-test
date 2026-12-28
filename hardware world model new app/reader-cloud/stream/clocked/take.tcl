read_liberty $::env(LIB)
read_db ../opt.odb
read_sdc stream.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
set_output_delay -clock word -max 2.80 [get_ports x_take]
report_checks -to [get_ports x_take] -path_delay max -digits 6
global_route -start_incremental
repair_timing -setup -setup_margin 0.02 -max_iterations 60
detailed_placement
check_placement -verbose
global_route -end_incremental
estimate_parasitics -global_routing
report_design_area
report_checks -to [get_ports x_take] -path_delay max -digits 6
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
write_db opt.odb
write_verilog gates.v
exit
