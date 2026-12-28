# Units are ns and pF. External pad networks belong to analog only.
create_clock -name launch -period 1.000 [get_ports clk]
create_clock -name capture -period 1.000 [get_ports rx_clk]
set_clock_groups -asynchronous -group launch -group capture
set_clock_uncertainty -setup 0.050 [all_clocks]
set_clock_uncertainty -hold 0.020 [all_clocks]
set_input_transition 0.050 [all_inputs]
set_clock_transition 0.050 [all_clocks]
set_input_delay -clock launch -min 0.10 [get_ports {in_valid in_data* rst_n}]
set_input_delay -clock launch -max 0.20 [get_ports {in_valid in_data* rst_n}]
set_input_delay -clock capture -min 0.10 -add_delay [get_ports rst_n]
set_input_delay -clock capture -max 0.20 -add_delay [get_ports rst_n]
# 0.5 UI center sampling at the receiver with a +/-100 ps arrival budget.
set_input_delay -clock capture -min 0.40 [get_ports rx_data*]
set_input_delay -clock capture -max 0.60 [get_ports rx_data*]
set_output_delay -clock launch -max 0.20 [get_ports {in_ready tx_clk}]
set_output_delay -clock launch -max 0.55 [get_ports tx_data*]
set_output_delay -clock launch -min 0.00 [get_ports {in_ready tx_clk tx_data*}]
set_output_delay -clock capture -max 0.20 [get_ports {out_data* out_valid frame_error}]
set_output_delay -clock capture -min 0.00 [get_ports {out_data* out_valid frame_error}]
# Small internal loads, no external pin capacitance.
set_load 0.005 [get_ports {out_data* out_valid frame_error in_ready}]
set_load 0.002 [get_ports {tx_data* tx_clk}]
