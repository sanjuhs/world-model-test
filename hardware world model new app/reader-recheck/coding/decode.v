// 32 lanes, 8 bits/lane per 125 MHz word. Input already assembled, sync stripped.
// Plane mode emits ordinary binary bitplanes. A downstream transpose is separate.
module unpack #(parameter PLANES = 0, DBI = 0) (
    input wire clk, start_pair,
    input wire [255:0] coded,
    input wire [31:0] flags,
    output reg [255:0] decoded
);
    wire [255:0] corrected;
    genvar i;
    generate for (i = 0; i < 32; i = i + 1) begin : lane
        assign corrected[8*i +: 8] = coded[8*i +: 8] ^
                                     (DBI ? flags[8*(i/8) +: 8] : 8'b0);
    end endgenerate

    generate if (PLANES) begin : inverse
        // Plane order: lo3, hi3, lo2, hi2, lo1, hi1, lo0, hi0.
        // The next binary plane is Gray xor the last same-parity result.
        reg [255:0] prior;
        always @(posedge clk) begin
            prior <= decoded;
            decoded <= corrected ^ (start_pair ? 256'b0 : prior);
        end
    end else begin : plain
        always @(posedge clk) decoded <= corrected;
    end endgenerate
endmodule
