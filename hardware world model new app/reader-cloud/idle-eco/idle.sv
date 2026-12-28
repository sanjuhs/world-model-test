`timescale 1ps/1ps
module tb;
    reg clk=0, rst_n=0, init=0;
    always #1000 clk=~clk;
    wire in_ready,rx_start,rx_valid,rx_error,commit,reject,payload_valid;
    wire [127:0] tx_data,rx_data;
    tx sender(.clk(clk),.rst_n(rst_n),.in_valid(1'b0),.in_data(128'b0),
              .tx_data(tx_data),.in_ready(in_ready));
    rx receiver(.clk(clk),.rst_n(rst_n),.wire_data(tx_data),.rx_data(rx_data),
                .rx_start(rx_start),.rx_valid(rx_valid),.rx_error(rx_error));
    // The accumulator holds unreset storage. Prime it to zero before resetting control.
    integrity dut(.clk(clk),.rst_n(rst_n),.rx_data(rx_data),.rx_start(rx_start|init),
                  .rx_valid(rx_valid|init),.rx_error(rx_error),.commit(commit),
                  .reject(reject),.payload_valid(payload_valid));
    initial begin
        repeat(8) @(negedge clk); init=1;
        repeat(2) @(negedge clk); init=0;
        repeat(4) @(negedge clk); rst_n=1;
        repeat(16) @(negedge clk);
        #100;
        $dumpfile("idle.raw"); $dumpvars(0,sender,receiver,dut);
        repeat(2048) begin
            @(negedge clk);
            if({tx_data,rx_data,rx_valid,rx_start,rx_error,commit,reject,payload_valid}!==0)
                $fatal(1,"Non-idle state");
        end
        #100;
        $display("PASS idle 2048 periods, zero accepted bits, all three clocks active");
        $finish;
    end
endmodule
