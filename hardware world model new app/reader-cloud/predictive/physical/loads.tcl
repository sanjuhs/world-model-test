set pdk $::env(ASAP)
set top $::env(TOP)
set corner $::env(CORNER)
set load $::env(LOAD)
foreach view [lsort [glob $pdk/$corner/*.lib]] {read_liberty $view}
read_db opt.odb
read_sdc block.sdc
source $pdk/setRC.tcl
set_propagated_clock [all_clocks]
if {$top eq "fold"} {
    set_load $load [get_ports out_valid]
    for {set i 0} {$i<60} {incr i} {
        set_load $load [get_ports [format {out_value[%d]} $i]]
    }
} else {
    set_load $load [all_outputs]
    if {$top eq "bridge"} {set_load [expr {2*$load}] [get_ports abort]}
}
if {$top eq "packer"} {set_input_transition -max 250 [get_ports in_*]}
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
puts "WINDOW [expr {$top in {packer bridge} ? 250 : 300}]"
report_worst_slack -max -digits 5
report_worst_slack -min -digits 5
report_check_types -max_slew -max_capacitance -min_pulse_width -min_period -clock_gating_setup -clock_gating_hold -violators -digits 5
puts PATHS
report_checks -path_delay min_max -fields {slew capacitance} -digits 5
puts OUTPUTS
report_checks -to [all_outputs] -path_delay min_max -fields {slew capacitance} -group_path_count 1000 -digits 5
puts INPUTS
exit
