read_liberty $::env(LIB)
read_db ../opt.odb
read_sdc stream.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
foreach margin {0.04 0.02 0.01} {
    global_route -start_incremental
    repair_design -slew_margin 14 -cap_margin 15
    repair_timing -setup -setup_margin $margin -max_iterations 40
    repair_timing -hold -allow_setup_violations -hold_margin 0.025 -max_buffer_percent 55 -max_iterations 15
    detailed_placement
    check_placement -verbose
    global_route -end_incremental
    estimate_parasitics -global_routing
}
report_design_area
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_check_types -max_slew -max_capacitance -violators -digits 5
write_db opt.odb
write_verilog gates.v
exit
