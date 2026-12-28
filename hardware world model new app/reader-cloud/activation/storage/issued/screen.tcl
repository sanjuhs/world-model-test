read_liberty $::env(LIB)
read_db opt.odb
read_sdc readpath.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
set_output_delay -clock slow -min [expr {-$::env(HOLD)}] [get_ports {ceb* addr*}]
set_load [expr {$::env(ADDR)*1e-3}] [get_ports addr*]
set_load [expr {$::env(CE)*1e-3}] [get_ports ceb*]
if {$::env(RELAXED)} {set_input_delay -clock slow -min 0.50 [get_ports q*]}
set_input_transition -max $::env(SLEW) [get_ports q*]
set_input_transition -min 0.014 [get_ports q*]
set_input_delay -clock slow -max $::env(LATE) [get_ports q*]
set_input_delay -clock slow -max $::env(TAKE) [get_ports take*]
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
puts "RULES"
report_check_types -max_capacitance -max_slew -violators -digits 6
puts "WORST"
report_checks -path_delay min_max -fields {slew capacitance} -digits 6
foreach src {q* take*} {
    puts "SOURCE $src"
    report_checks -from [get_ports $src] -path_delay max -fields {slew capacitance} -digits 6
}
foreach out {x* addr* ceb*} {
    puts "PORT $out"
    report_checks -to [get_ports $out] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 288
}
if {$::env(POWER)==1} {
    delete_clock [all_clocks]
    create_clock -name virtual -period 6.0
    set_input_delay -clock virtual 0 [get_ports clk]
    set_input_transition 0.050 [get_ports clk]
    foreach tag {repeat8 rotate8 repeat14 rotate14 zeros quiet} {
        puts "ACTIVITY $tag"
        read_vcd -scope run/reader $tag.vcd
        report_activity_annotation
        report_power -digits 9
    }
}
exit
