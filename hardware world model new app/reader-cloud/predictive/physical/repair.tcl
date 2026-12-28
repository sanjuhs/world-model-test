set pdk $::env(ASAP)
set corner $::env(CORNER)
foreach view [lsort [glob $pdk/$corner/*.lib]] {read_liberty $view}
if {$corner eq "SS"} {read_db tt.odb} else {read_db ss.odb}
read_sdc block.sdc
source $pdk/setRC.tcl
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
report_worst_slack -max -digits 5
report_worst_slack -min -digits 5
foreach pass {0 1} {
    global_route -start_incremental
    if {$corner eq "SS"} {
        repair_design -slew_margin 10 -cap_margin 10
        repair_timing -setup -setup_margin 55 -max_iterations 40
    }
    repair_timing -hold -allow_setup_violations -hold_margin 15 -max_buffer_percent 70 -max_iterations 40
    detailed_placement
    check_placement -verbose
    global_route -end_incremental
    estimate_parasitics -global_routing
    report_worst_slack -max -digits 5
    report_worst_slack -min -digits 5
}
report_design_area
report_check_types -max_slew -max_capacitance -violators -digits 4
report_checks -path_delay min_max -fields {slew capacitance} -digits 5
if {$corner eq "SS"} {write_db ss.odb} else {
    write_db opt.odb
    write_verilog gates.v
}
exit
