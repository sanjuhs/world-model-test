read_liberty tt.lib
read_db initial.odb
read_sdc dot.sdc
set_propagated_clock [all_clocks]
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
estimate_parasitics -global_routing
global_route -start_incremental
repair_design -cap_margin 20 -slew_margin 10
repair_timing -setup -setup_margin 0.120 -max_iterations 20
detailed_placement
check_placement -verbose
global_route -end_incremental
estimate_parasitics -global_routing
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_check_types -max_slew -max_capacitance -violators -digits 5
report_design_area
write_db dot.odb
write_verilog gates.v
exit
