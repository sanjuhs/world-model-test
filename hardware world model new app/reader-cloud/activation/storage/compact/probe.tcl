read_liberty $::env(LIB)
read_db $::env(SOURCE)/opt.odb
read_sdc $::env(SOURCE)/screen.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
set_output_delay -clock slow -min [expr {-$::env(HOLD)}] [get_ports {ceb addr*}]
foreach scenario {ref ext gate short early light heavy} {
    set load 0.020
    set slew 0.250
    set qmin 0.10
    set take 4.10
    set qlate 3.35
    if {$scenario eq "ref"} {set take 3.50}
    if {$scenario eq "ext"} {set take 3.93}
    if {$scenario eq "short"} {set load 0.009; set slew 0.014}
    if {$scenario eq "early"} {set load 0.009; set slew 0.014; set qmin 0.50}
    if {$scenario eq "light"} {set load 0.009}
    if {$scenario eq "heavy"} {set load 0.050; set slew 0.5; set qlate 3.6}
    set_input_delay -clock slow -max $take [get_ports take*]
    set_input_delay -clock slow -max $qlate [get_ports q*]
    set_input_delay -clock slow -min $qmin [get_ports q*]
    set_input_transition $slew [get_ports q*]
    set_load $load [get_ports {ceb addr*}]
    estimate_parasitics -global_routing
    puts "CASE $scenario $load $slew $take $qlate $qmin"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_check_types -max_slew -max_capacitance -violators
    puts "HOLD"
    report_checks -path_delay min -fields {slew capacitance} -digits 6
    foreach source {q* take*} {
        puts "INPUT $source"
        report_checks -from [get_ports $source] -path_delay max -fields {slew capacitance} -digits 6
    }
    foreach dest {x* ceb addr*} {
        puts "OUTPUT $dest"
        report_checks -to [get_ports $dest] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 288
    }
}
exit
