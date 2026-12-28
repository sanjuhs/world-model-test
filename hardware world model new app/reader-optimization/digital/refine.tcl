read_liberty tt.lib
read_db base.odb
read_sdc reader.sdc
set_propagated_clock [all_clocks]
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
foreach margin {0.080 0.045 0.025} {
    global_route -start_incremental
    repair_design
    repair_timing -setup -setup_margin $margin -max_iterations 100
    if {$::env(SIDE) == 183} {
        repair_timing -hold -allow_setup_violations -hold_margin 0.012 -max_buffer_percent 95 -max_iterations 8
    } else {
        repair_timing -hold -hold_margin 0.012 -max_buffer_percent 30 -max_iterations 8
    }
    detailed_placement
    check_placement -verbose
    global_route -end_incremental
    estimate_parasitics -global_routing
    puts "STEP $margin"
    report_design_area
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_check_types -max_slew -max_capacitance -violators
    write_db pass$margin.odb
    write_verilog pass$margin.v
}
exit
