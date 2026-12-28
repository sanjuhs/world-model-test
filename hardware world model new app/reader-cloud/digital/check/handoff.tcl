# Envelope of the original RX output paths, rounded outward. Additional
# delays model possible integration wiring to the independent checker.
read_liberty $::env(LIB)
read_db ss_opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
if {$::env(LIB) eq "tt.lib"} {
    set early 0.319
    set late 0.437
} else {
    set early 0.563
    set late 0.757
}
set_input_delay -clock core -min $early [get_ports rx_*]
foreach extra {0.000 0.025 0.050 0.100} {
    set_input_delay -clock core -max [expr {$late+$extra}] [get_ports rx_*]
    puts "ENVELOPE early_ns=$early late_ns=$late extra_ns=$extra"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_checks -from [get_ports rx_*] -path_delay max -group_path_count 1 -digits 6
}
exit
