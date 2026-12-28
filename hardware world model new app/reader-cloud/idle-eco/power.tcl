read_liberty tt.lib
read_db ss_opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
report_design_area
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
set scope [dict get {tx sender rx receiver checker dut} $::env(ENDPOINT)]
foreach tag $::env(CASES) {
    puts "ACTIVITY $tag"
    set file ../$tag.vcd
    if {$scope=="dut" && $tag!="idle"} {set file ../checker_$tag.vcd}
    read_vcd -scope tb/$scope $file
    report_activity_annotation
    report_power -digits 8
}
exit
