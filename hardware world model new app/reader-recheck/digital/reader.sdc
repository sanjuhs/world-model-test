# Units ns and pF. The two chip endpoints have no internal path to each other.
set fast [expr {2.0/$::env(RATE)}]
set word [expr {4*$fast}]
create_clock -name tx_fast -period $fast [get_ports tx_fast]
create_clock -name tx_word -period $word [get_ports tx_word]
create_clock -name rx_fast -period $fast [get_ports rx_fast]
# Virtual consumer clock. The 4 RX pair banks are the output word register.
create_clock -name rx_word -period $word
set_clock_groups -asynchronous -group {tx_fast tx_word} -group {rx_fast rx_word}
set_clock_uncertainty -setup 0.050 [all_clocks]
set_clock_uncertainty -hold 0.020 [all_clocks]
set_input_transition 0.050 [all_inputs]
set_clock_transition 0.050 [all_clocks]
set_input_delay -clock tx_word -min 0.30 [get_ports {in_valid in_data*}]
set_input_delay -clock tx_word -max 0.50 [get_ports {in_valid in_data*}]
set_input_delay -clock tx_fast -min 0.25 [get_ports tx_rst_n]
set_input_delay -clock tx_fast -max 0.35 [get_ports tx_rst_n]
set_input_delay -clock rx_fast -min 0.25 [get_ports {rx_rst_n rx_valid}]
set_input_delay -clock rx_fast -max 0.35 [get_ports {rx_rst_n rx_valid}]
# Full-cycle paired handoffs to/from DDR macro. No pin loads.
set_output_delay -clock tx_fast -max 0.20 [get_ports {tx_even* tx_odd*}]
set_output_delay -clock tx_fast -min 0.00 [get_ports {tx_even* tx_odd*}]
set_input_delay -clock rx_fast -min 0.30 [get_ports {rx_even* rx_odd*}]
set_input_delay -clock rx_fast -max 0.40 [get_ports {rx_even* rx_odd*}]
set_output_delay -clock rx_word -max 0.20 [get_ports out_data*]
set_output_delay -clock rx_word -min 0.00 [get_ports out_data*]
set_load 0.005 [get_ports out_data*]
set_load 0.002 [get_ports {tx_even* tx_odd*}]
