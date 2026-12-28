set pdk $::env(ASAP)
set corner $::env(CORNER)
foreach file [lsort [glob $pdk/$corner/*.lib]] {read_liberty $file}
read_db $::env(BRIDGE)/opt.odb
read_sdc $::env(BRIDGE)/block.sdc
source $pdk/setRC.tcl
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
foreach limits {{25 250} {10 300} {5 350}} {
    lassign $limits early late
    set_input_transition -min $early [get_ports rx*]
    set_input_transition -max $late [get_ports rx*]
    puts "CASE $early $late"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_check_types -max_slew -max_capacitance -min_pulse_width -min_period -clock_gating_setup -clock_gating_hold -violators -digits 5
}
exit
