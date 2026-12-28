read_liberty $::env(LIB)
read_db opt.odb
read_sdc screen.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
if {[info exists ::env(HOLD)]} {
    set_output_delay -clock slow -min [expr {-$::env(HOLD)}] [get_ports ceb*]
}
set early $::env(EARLY)
set_output_delay -clock slow -max [expr {6.0-$::env(LATEST)}] [get_ports x*]
set_load [expr {$::env(CE_LOAD)/1000.}] [get_ports ceb*]
set_input_transition $early [get_ports q*]
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
puts "RULES"
report_check_types -max_slew -max_capacitance -violators
puts "WORST"
report_checks -path_delay min_max -fields {slew capacitance} -digits 6
foreach source {q* take*} {
    puts "SOURCE $source"
    report_checks -from [get_ports $source] -path_delay max -fields {slew capacitance} -digits 6
}
foreach dest {x* ceb*} {
    puts "SINK $dest"
    report_checks -to [get_ports $dest] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 288
}
if {$::env(CE_LOAD)==20} {
    if {[info exists ::env(HOLD)]} {
        # Timing above retains propagated clocks. For power only, use VCD
        # edges on all pins, including downstream clock-gate outputs.
        delete_clock [all_clocks]
        create_clock -name virtual -period 6.0
        set_input_delay -clock virtual 0 [get_ports clk]
        set_input_transition 0.050 [get_ports clk]
    }
    foreach tag {random quantized quiet} {
        puts "ACTIVITY $tag"
        read_vcd -scope replay/feeder $tag.vcd
        report_activity_annotation
        report_power -digits 9
    }
}
exit
