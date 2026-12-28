read_liberty $::env(LIB)
read_db opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
foreach margin {0.05 0.03 0.02 0.015} {
    global_route -start_incremental
    repair_design -slew_margin 15 -cap_margin 20
    repair_timing -setup -setup_margin $margin -max_iterations 40
    repair_timing -hold -allow_setup_violations -hold_margin 0.015 -max_buffer_percent 75 -max_iterations 20
    detailed_placement
    check_placement -verbose
    global_route -end_incremental
    estimate_parasitics -global_routing
}
report_design_area
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_check_types -max_slew -max_capacitance -violators -digits 5
write_db ss_opt.odb
write_verilog ss_opt.v
exit
