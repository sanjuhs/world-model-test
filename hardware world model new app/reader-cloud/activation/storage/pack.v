// Predecoded synchronous SRAM request stream. Accepted addresses may arrive
// in any order. The RAM result for an issue is sampled one cycle later.
module pack(input wire clk, rst_n, valid_address, consume,
            input wire [127:0] q,
            output wire issue,ready,output wire [95:0] data,
            output reg fault);
    reg [383:0] buffer;
    reg [3:0] count;  // units of 32 bits
    reg pending;
    wire [4:0] incoming=count+(pending ? 5'd4 : 5'd0);
    assign issue=rst_n && valid_address && incoming<=8;
    assign ready=count>=3;
    assign data=buffer[95:0];
    wire pop=consume && ready;
    wire [383:0] merged=buffer | (pending ? ({256'b0,q} << (32*count)) : 384'b0);
    always @(posedge clk) begin
        if (!rst_n) begin
            count<=0;
            pending<=0;
            buffer<=0;
            fault<=0;
        end else begin
            pending<=issue;
            if (incoming>12 || (consume && !ready)) fault<=1;
            count<=incoming-(pop ? 3 : 0);
            buffer<=pop ? merged>>96 : merged;
        end
    end
endmodule
