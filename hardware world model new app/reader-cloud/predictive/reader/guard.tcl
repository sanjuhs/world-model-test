set pdk $::env(ASAP)
set corner $::env(CORNER)
foreach file [lsort [glob $pdk/$corner/*.lib]] {read_liberty $file}
read_db opt.odb
read_sdc block.sdc
source $pdk/setRC.tcl
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
foreach late {335 400 430 480 500} {
    for {set i 0} {$i<128} {incr i} {
        set pin [get_ports [format {wire_data[%d]} $i]]
        set_input_delay -clock core -max [expr {$late+500*($i%4)}] $pin
    }
    foreach slew {5 19 34 50 100} {
        set_input_transition $slew [get_ports wire_data*]
        puts "CASE $late $slew"
        report_worst_slack -max -digits 6
        report_worst_slack -min -digits 6
        report_check_types -max_slew -max_capacitance -min_pulse_width -min_period -clock_gating_setup -clock_gating_hold -violators -digits 5
        puts ROUTE
        report_checks -from [get_ports wire_data*] -path_delay min_max -digits 6 -format end -sort_by_slack
    }
}
exit
