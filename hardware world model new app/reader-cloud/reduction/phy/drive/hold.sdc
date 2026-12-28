set_input_transition -min 0.005 [get_ports wire_data*]
for {set i 0} {$i<128} {incr i} {
    set p [get_ports [format {wire_data[%d]} $i]]
    set_input_delay -clock core -min [expr {0.270+0.5*($i%4)}] $p
    set_input_delay -clock core -max [expr {0.430+0.5*($i%4)}] $p
}
