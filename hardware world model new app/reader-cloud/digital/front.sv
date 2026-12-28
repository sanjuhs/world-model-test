`timescale 1ps/1ps
// Behavioral 4-to-1 serializer, held back half, four independently timed
// samplers. Timing stimuli only, no synthesis or extra power charged here.
module frontend(input clk, input [127:0] tx_data, input [127:0] fault,
                output reg [127:0] wire_data);
    wire [127:0] #400 pins = tx_data;
    reg [127:0] held, mask, saved_mask;
    reg [31:0] serial;
    wire [31:0] #100 delayed = serial;
    always @(posedge clk) mask <= fault;
    task drive(input integer phase);
        integer i;
        begin
            for(i=0;i<32;i=i+1)
                serial[i] = (phase<2 ? pins[4*i+phase] : held[4*i+phase]) ^ saved_mask[4*i+phase];
        end
    endtask
    task sample(input integer phase);
        integer i;
        begin
            for(i=0;i<32;i=i+1) wire_data[4*i+phase] <= #250 delayed[i];
        end
    endtask
    always begin
        @(negedge clk);
        held=pins;
        saved_mask=mask;
        drive(0); #500 drive(1); #500 drive(2); #500 drive(3);
    end
    always begin
        @(negedge clk); #450 sample(0); #500 sample(1); #500 sample(2); #500 sample(3);
    end
endmodule
