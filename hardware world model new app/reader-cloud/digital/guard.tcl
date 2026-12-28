# Check two illustrative joint envelopes on the unchanged routed RX.
read_liberty $::env(LIB)
read_db ss_opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
if {$::env(LIB) eq "tt.lib"} {
    set slew 0.019
    set early 0.270
    set late 0.335
} else {
    set slew 0.034
    set early 0.270
    set late 0.430
}
foreach tr [list 0.005 $slew 0.050] {
    set_input_transition $tr [get_ports wire_data*]
    for {set i 0} {$i < 128} {incr i} {
        set p [get_ports [format {wire_data[%d]} $i]]
        set_input_delay -clock core -min [expr {$early+0.5*($i%4)}] $p
        set_input_delay -clock core -max [expr {$late+0.5*($i%4)}] $p
    }
    puts "JOINT slew_ns=$tr min_ns=$early max_ns=$late"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_check_types -max_slew -max_capacitance -violators
    report_checks -from [get_ports wire_data*] -path_delay min_max -sort_by_slack -group_path_count 1 -digits 6
}
exit
