read_liberty $::env(LIB)
read_db opt.odb
read_sdc share.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
report_design_area
set_input_transition 0.150 [get_ports take*]
foreach spec [list [list $::env(LOAD) $::env(LATE)]] {
    lassign $spec load late
    set_load [expr {0.001*$load}] [get_ports x*]
    set_input_delay -clock slow -max $late [get_ports data*]
    estimate_parasitics -global_routing
    report_parasitic_annotation
    puts "POINT $load $late"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    puts "RULES"
    report_check_types -max_slew -max_capacitance -violators
    puts "SLEW"
    report_checks -to [get_ports x*] -path_delay max -fields {slew capacitance} -digits 6 -group_path_count 288 -endpoint_path_count 1
    puts "EARLY"
    report_checks -to [get_ports x*] -path_delay min -fields {slew capacitance} -digits 6
    puts "DATA"
    report_checks -from [get_ports data*] -to [get_ports x*] -path_delay max -fields {slew capacitance} -digits 6
    puts "REQUEST"
    report_checks -from [get_ports take*] -to [get_ports read_en] -path_delay max -fields {slew capacitance} -digits 6
    if {$late==0.5} {
        foreach tag {random quantized quiet} {
            puts "ACTIVITY $tag"
            read_vcd -scope replay/feeder $tag.vcd
            report_activity_annotation
            report_power -digits 9
        }
    }
}
exit
