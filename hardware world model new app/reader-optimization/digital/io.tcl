read_liberty tt.lib
read_db opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
foreach port {tx_data* tx_clk} {
    puts "OUTPUT $port"
    report_checks -to [get_ports $port] -path_delay min_max -digits 6
}
foreach late {0.600 0.687 0.800 0.900} {
    puts "LATEST_NS $late"
    set_input_delay -clock capture -max $late [get_ports rx_data*]
    report_checks -from [get_ports rx_data*] -path_delay min_max -digits 6
}
exit
