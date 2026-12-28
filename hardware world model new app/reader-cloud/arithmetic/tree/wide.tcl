read_liberty $::env(LIB)
read_db ../opt.odb
read_sdc stream.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
set_input_delay -clock word -max 3.90 [get_ports x]
set_input_transition -min 0.025 [get_ports x]
set_input_transition -max 0.300 [get_ports x]
set_input_transition -min 0.025 [get_ports rx*]
set_input_transition -max 0.500 [get_ports rx*]
set_output_delay -clock word -max 2.60 [get_ports x_take]
report_checks -from [get_ports rx*] -path_delay max -digits 6
foreach margin {0.045 0.02} {
    global_route -start_incremental
    repair_timing -setup -setup_margin $margin -max_iterations 15
    repair_timing -hold -allow_setup_violations -hold_margin 0.004 -max_buffer_percent 30 -max_iterations 10
    detailed_placement
    check_placement -verbose
    global_route -end_incremental
    estimate_parasitics -global_routing
}
report_checks -from [get_ports rx*] -path_delay max -digits 6
report_design_area
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
write_db opt.odb
write_verilog gates.v
exit
