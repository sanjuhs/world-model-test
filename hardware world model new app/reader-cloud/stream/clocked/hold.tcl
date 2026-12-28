# Fast-corner repair at the actual 6 ns operating constraint. Keep the
# original slow repair intact for an explicit before/after comparison.
read_liberty $::env(LIB)
read_db ../opt.odb
read_sdc stream.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
global_route -start_incremental
repair_timing -hold -allow_setup_violations -hold_margin 0.010 -max_buffer_percent 30 -max_iterations 15
detailed_placement
check_placement -verbose
global_route -end_incremental
estimate_parasitics -global_routing
report_design_area
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
write_db opt.odb
write_verilog gates.v
exit
