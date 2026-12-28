// Streaming 8-way dot product. first starts a new row on an accepted beat.
// Each beat is eight signed 4-bit weights and eight signed 8-bit activations.
module dot(
    input wire clk, rst_n, valid, first,
    input wire [31:0] w,
    input wire [63:0] x,
    output reg out_valid,
    output reg signed [23:0] acc
);
    wire signed [11:0] product [0:7];
    genvar i;
    generate for (i = 0; i < 8; i = i + 1) begin : lane
        wire signed [3:0] weight = w[4*i +: 4];
        wire signed [7:0] activation = x[8*i +: 8];
        assign product[i] = weight * activation;
    end endgenerate

    reg signed [13:0] lo, hi;
    reg pending, clear;
    always @(posedge clk) begin
        lo <= product[0] + product[1] + product[2] + product[3];
        hi <= product[4] + product[5] + product[6] + product[7];
        clear <= first;
        pending <= valid && rst_n;
        if (!rst_n) begin
            out_valid <= 0;
            acc <= 0;
        end else begin
            out_valid <= pending;
            if (pending)
                acc <= (clear ? 24'sd0 : acc) + lo + hi;
        end
    end
endmodule
