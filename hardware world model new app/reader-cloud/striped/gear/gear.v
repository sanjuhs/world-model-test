// One pre-encoded lane. The first active rising edge consumes bits [3:0]
// directly while all remaining nibbles enter the gated holding bank.
module gear(
    input wire clk, rst_n, run,
    input wire [63:0] in_data,
    output wire take,
    output reg [3:0] tx_data
);
    reg [3:0] phase;
    reg [63:4] held;
    wire [63:0] word={held,in_data[3:0]};
    assign take = rst_n && run && phase == 0;
    always @(posedge clk) begin
        if (!rst_n) phase <= 0;
        else if (run) phase <= phase+1'b1;
        if (take) held <= in_data[63:4];
        tx_data <= rst_n && run ? word[4*phase+:4] : 4'b0;
    end
endmodule
