read_liberty tt.lib
read_db pass0.025.odb
read_sdc reader.sdc
set_propagated_clock [all_clocks]
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
foreach margin {0.065 0.050 0.035 0.020 0.010} {
    global_route -start_incremental
    repair_timing -setup -setup_margin $margin -max_iterations 120 -max_passes 30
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
