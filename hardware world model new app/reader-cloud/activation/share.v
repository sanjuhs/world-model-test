// One 96-bit activation word contains the three verification positions.
// All three engines see the same input column but different output rows.
// The external source holds data until read_en. A second word covers skew.
module share(
    input wire clk, rst_n,
    input wire [2:0] take,
    input wire [95:0] data,
    output wire read_en,
    output wire [287:0] x,
    output reg error
);
    reg [95:0] previous;
    reg [2:0] lag;
    wire [2:0] fetch = take & ~lag;
    assign read_en = |fetch;
    genvar i;
    generate for(i=0;i<3;i=i+1) begin: unpack
        assign x[96*i+:96] = lag[i] ? previous : data;
    end endgenerate
    always @(posedge clk) begin
        if (!rst_n) begin
            lag <= 0;
            error <= 0;
        end else begin
            if (read_en) previous <= data;
            if (read_en && |(lag & ~take)) error <= 1;
            lag <= (lag & ~take) | ({3{read_en}} & (~take | lag));
        end
    end
endmodule
