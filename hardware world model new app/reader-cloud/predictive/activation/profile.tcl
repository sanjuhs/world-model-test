set profile $::env(PROFILE)
set hold [dict get {TT 246 SS 452 FF 187} $corner]
set_output_delay -clock slow -min [expr {-$hold}] [get_ports {addr* ceb}]
# x fF, SRAM control fF, late Q arrival, late Q slew, latest take, earliest Q.
lassign [dict get {
    light   {8 9 3350 80 3500 100}
    base    {8 20 3350 270 3500 100}
    local   {8 20 3350 270 3500 100}
    localguard {8 20 3600 300 4100 100}
    fasttake {8 20 3600 300 4100 100}
    linked {8 20 3600 300 4100 100}
    forward {8 20 3400 370 4100 500}
    late    {8 20 3400 370 4100 100}
    route   {8 50 3400 370 4100 100}
    guard   {8 20 3600 300 4100 100}
    short   {3 9 3600 300 4100 100}
    medium  {15 20 3600 300 4100 100}
    long    {30 50 3600 300 4100 100}
    raw     {8 20 3600 500 4100 100}
} $profile] out_load mem_load late slew take early
puts "PROFILE $profile $out_load $mem_load $late $slew $take $early $hold"
set_load $out_load [get_ports x*]
set_load $mem_load [get_ports {addr* ceb}]
set_input_transition -max $slew [get_ports q*]
set_input_delay -clock slow -min $early [get_ports q*]
set_input_delay -clock slow -max $late [get_ports q*]
set_input_delay -clock slow -max $take [get_ports take*]
if {$profile in {local localguard fasttake linked}} {
    set_load 3 [get_ports fault]
}
if {$profile eq "fasttake" || $profile eq "linked"} {
    set_input_transition -min 10 [get_ports take*]
    if {$profile eq "linked"} {set_input_delay -clock slow -min 200 [get_ports take*]}
}
