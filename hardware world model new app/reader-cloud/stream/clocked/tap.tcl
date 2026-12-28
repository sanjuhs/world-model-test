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
# Branch before the existing cell delay. Keep the original buffer string
# on the internal path to preserve the clock-enable hold margin.
make_net take_internal
set internal [get_nets take_internal*]
if {[llength $internal] != 1} {error "check allocated net"}
set selected [get_full_name [lindex $internal 0]]
disconnect_pin x_take wire6/Y
disconnect_pin x_take load_slew5/A
connect_pin $selected wire6/Y
connect_pin $selected load_slew5/A
make_instance take_driver BUFX16H7R
place_inst -name take_driver -location {94 271} -status PLACED
connect_pin net6 take_driver/A
connect_pin x_take take_driver/Y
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
