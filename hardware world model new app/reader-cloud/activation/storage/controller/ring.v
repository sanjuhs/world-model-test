// Three 128-bit SRAM returns make four 96-bit vectors. The write side
// advances modulo 3 and the read side modulo 4 without shifting stored data.
// Start continuous consumption after two accepted priming cycles. Only data
// with ready=1 is meaningful. A read request reserves space for the following
// cycle's q before considering any pop on this edge.
module pack(input wire clk, rst_n, valid_address, consume,
            input wire [127:0] q,
            output wire issue,ready,output wire [95:0] data,
            output reg fault);
    reg [127:0] a, b, c;
    reg [2:0] wr;
    reg [1:0] rd;
    reg [3:0] count;  // stored 32-bit words, excluding pending
    reg pending;
    wire [4:0] incoming = {1'b0,count} + (pending ? 5'd4 : 5'd0);
    wire [4:0] after_pop = incoming - 5'd3;
    assign issue = rst_n && valid_address && incoming <= 5'd8;
    assign ready = count >= 4'd3;
    wire pop = consume && ready;

    // Gray order 00, 01, 11, 10. Only one select changes per transfer.
    assign data = rd[1] ? (rd[0] ? {c[31:0],b[127:64]} : c[127:32])
                        : (rd[0] ? {b[63:0],a[127:96]} : a[95:0]);

    // A pop never drives the 384 storage bits. Their contents need no reset,
    // since count, pending and both pointers are cleared before playback.
    always @(posedge clk) begin
        if (pending && wr[0]) a <= q;
        if (pending && wr[1]) b <= q;
        if (pending && wr[2]) c <= q;
        if (!rst_n) begin
            count <= 0;
            pending <= 0;
            wr <= 3'b001;
            rd <= 2'b00;
            fault <= 0;
        end else begin
            pending <= issue;
            if (pending) wr <= {wr[1:0],wr[2]};
            if (pop) rd <= {rd[0],!rd[1]};
            count <= pop ? after_pop[3:0] : incoming[3:0];
            if (incoming > 5'd12 || (consume && !ready)) fault <= 1;
        end
    end
endmodule
