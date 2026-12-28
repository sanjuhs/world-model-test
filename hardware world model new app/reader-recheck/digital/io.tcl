read_liberty $::env(LIB)
read_db opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
puts "TX INTERFACE"
report_checks -to [get_ports {tx_even* tx_odd*}] -path_delay min_max -sort_by_slack -group_path_count 1 -digits 6
puts "RX INTERFACE"
report_checks -from [get_ports {rx_even* rx_odd*}] -path_delay min_max -sort_by_slack -group_path_count 1 -digits 6
exit
