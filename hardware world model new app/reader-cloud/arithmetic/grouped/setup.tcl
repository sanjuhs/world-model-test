read_liberty $::env(LIB)
read_db ../opt.odb
read_sdc stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
set_output_delay -clock word -max 2.80 [get_ports x_take]
foreach margin {0.10 0.04} {
    global_route -start_incremental
    repair_timing -setup -setup_margin $margin -max_iterations 70
    detailed_placement
    check_placement -verbose
    global_route -end_incremental
    estimate_parasitics -global_routing
}
report_design_area
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_check_types -max_slew -max_capacitance -violators -digits 6
write_db opt.odb
write_verilog gates.v
exit
