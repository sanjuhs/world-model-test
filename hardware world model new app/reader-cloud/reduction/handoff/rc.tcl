read_liberty $::env(LIB)
read_db opt.odb
read_sdc bridge.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
report_parasitic_annotation -report_unannotated
exit
