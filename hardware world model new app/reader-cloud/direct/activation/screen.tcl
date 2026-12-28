read_liberty $::env(LIB)
read_db opt.odb
read_sdc ../stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
foreach mode {uniform base early stress} {
    if {$mode eq "base"} {
        set_output_delay -clock slow -min [expr {-$::env(HOLD)}] [get_ports {addr* ceb* gweb}]
    }
    if {$mode eq "early"} {
        set_input_delay -clock slow -min 0.500 [get_ports q*]
    }
    if {$mode eq "stress"} {
        set_input_delay -clock slow -min 0.100 [get_ports q*]
        set_input_delay -clock slow -max 3.600 [get_ports q*]
        set_input_delay -clock slow -max 4.300 [get_ports take*]
        set_load 0.050 [get_ports ceb*]
        set_load 0.150 [get_ports {addr* gweb}]
    }
    puts "MODE $mode"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    puts "RULES"
    report_check_types -max_capacitance -max_slew -violators -digits 6
    puts "DETAIL"
    report_checks -path_delay min_max -fields {slew capacitance} -digits 6
    foreach output {x* addr* ceb* gweb} {
        puts "OUTPUT $output"
        report_checks -to [get_ports $output] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 96
    }
}
exit
