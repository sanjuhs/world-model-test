read_liberty $::env(LIB)
read_db ../opt.odb
read_sdc stream.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
global_route -start_incremental
set previous [get_full_name [get_nets -of_objects [get_pins take_driver/A]]]
if {![regexp {^net[0-9]+$} $previous]} { error "unexpected branch" }
disconnect_pin $previous take_driver/A
connect_pin take_internal take_driver/A
if {[info exists ::env(MOVE)]} {
  set b [ord::get_db_block]
  set it [[$b findNet take_internal] getITerms]
  foreach pin $it {
    if {[$pin getIoType] eq "OUTPUT"} { set where [[$pin getInst] getLocation] }
  }
  set driver [$b findInst take_driver]
  $driver setLocation {*}$where
}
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
