// Fixed-slot one-direction partial sum link. step is a shared enable.
// A packet advances only when step=1. The global slot schedule avoids
// combinational ready loops. Input and local tokens must have matching tags
// to merge. An unequal pair raises an error pulse in the output slot.
module hop #(parameter W=32) (
    input wire clk, rst_n, step,
    input wire ring_valid, local_valid,
    input wire [W-1:0] ring_word, local_word,
    input wire [11:0] ring_tag, local_tag,
    output wire [W-1:0] out_word,
    output wire [11:0] out_tag,
    output wire out_valid, mismatch
);
    wire both = ring_valid && local_valid;
    wire conflict = both && (ring_tag != local_tag);
    wire accept = (ring_valid || local_valid) && !conflict;
    // Modulo 2^W arithmetic on already aligned operands. Absent operands
    // do not need to be driven to zero by the external scheduler.
`ifdef PREFIX
    // Parallel prefix carry network. Retain intermediate generate signals
    // as synthesis boundaries to avoid rebuilding a serial carry path.
    localparam L=$clog2(W);
    wire [W-1:0] p [0:L];
    (* keep *) wire [W-1:0] g [0:L];
    assign g[0] = ring_word & local_word;
    assign p[0] = ring_word | local_word;
    genvar s,j;
    generate for (s=0; s<L; s=s+1) begin : stage
        for (j=0; j<W; j=j+1) begin : bitpos
            if (j >= (1<<s)) begin : pair
                assign g[s+1][j] = g[s][j] | (p[s][j] & g[s][j-(1<<s)]);
                assign p[s+1][j] = p[s][j] & p[s][j-(1<<s)];
            end else begin : copy
                assign g[s+1][j] = g[s][j];
                assign p[s+1][j] = p[s][j];
            end
        end
    end endgenerate
    wire [W-1:0] merged = ring_word ^ local_word ^ {g[L][W-2:0],1'b0};
`else
    wire [W-1:0] merged = ring_word + local_word;
`endif
    reg [W-1:0] data;
    reg [11:0] tag;
    reg valid, bad;
    always @(posedge clk) begin
        if (!rst_n) begin
            valid <= 0;
            bad <= 0;
        end else if (step) begin
            valid <= accept;
            bad <= conflict;
        end
        if (rst_n && step && accept) begin
            data <= both ? merged : ring_valid ? ring_word : local_word;
            tag <= ring_valid ? ring_tag : local_tag;
        end
    end

    // One explicit core buffer per outgoing wire. No off-chip pad.
`ifdef PHYSICAL
    wire [W+13:0] payload = {bad,valid,tag,data};
    wire [W+13:0] driven;
    genvar i;
    generate for (i=0; i<W+14; i=i+1) begin : drivers
        BUFX16H7R link(.A(payload[i]),.Y(driven[i]));
    end endgenerate
    assign {mismatch,out_valid,out_tag,out_word} = driven;
`else
    assign {mismatch,out_valid,out_tag,out_word} = {bad,valid,tag,data};
`endif
endmodule
