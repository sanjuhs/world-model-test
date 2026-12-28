read_liberty $::env(LIB)
read_db ss_opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
check_setup -verbose
report_parasitic_annotation
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_tns -max -digits 6
report_tns -min -digits 6
report_checks -path_delay min_max -digits 6
report_check_types -max_slew -max_capacitance -violators -digits 5
for {set j 0} {$j < 4} {incr j} {
  set ports {}
  for {set i $j} {$i < 128} {incr i 4} {
    if {$::env(ENDPOINT) eq "tx"} { set port tx_data } else { set port wire_data }
    lappend ports [get_ports [format {%s[%d]} $port $i]]
  }
  puts "PHASE $j"
  if {$::env(ENDPOINT) eq "tx"} {
    report_checks -to $ports -path_delay min_max -sort_by_slack -group_path_count 1 -digits 6
  } else {
    report_checks -from $ports -path_delay min_max -sort_by_slack -group_path_count 1 -digits 6
  }
}
exit
