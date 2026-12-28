// A single 256 x 128 SRAM stores two complete 96-word activation chunks.
// Sample start on the final fill edge. The first read is on the next edge.
// A synchronous SRAM drives q one edge after each issued address.
// done pulses after the final request, before returned data finishes draining.
// The external scheduler waits for all 3 x 128 x trios consumer accepts
// before starting the next operation. start while issuing is ignored.
module compact(
    input wire clk, rst_n, start,
    input wire [2:0] take,
    input wire [11:0] trios, switch_at,
    input wire [127:0] q,
    output wire [7:0] addr,
    output wire ceb,
    output reg done,
    output wire issue, ready, fault,
    output wire [287:0] x
);
    reg running, second;
    reg [11:0] left, first;
    reg [2:0] page;
    reg [4:0] offset;
    assign addr = {page, offset};
    assign ceb = ~issue;

    // Change the base at most once, after switch_at complete trios.
    // Zero disables switching. Values >= trios cannot switch before the end.
    always @(posedge clk) begin
        if (!rst_n) begin
            running <= 0;
            done <= 0;
            page <= 0;
            offset <= 0;
        end else begin
            done <= 0;
            if (!running) begin
                if (start) begin
                    left <= trios;
                    first <= switch_at;
                    second <= 0;
                    page <= 0;
                    offset <= 0;
                    running <= |trios;
                    done <= ~|trios;
                end
            end else if (issue) begin
                offset <= offset + 1'b1;
                if (&offset) begin
                    if (page == 2 || page == 5) begin
                        if (left == 1) begin
                            running <= 0;
                            done <= 1;
                        end else begin
                            page <= second || (first == 1) ? 3 : 0;
                            second <= second || (first == 1);
                            if (first != 0) first <= first - 1'b1;
                            left <= left - 1'b1;
                        end
                    end else page <= page + 1'b1;
                end
            end
        end
    end

    wire consume, bad, overflow;
    wire [95:0] data;
    pack words(.clk(clk), .rst_n(rst_n), .valid_address(running),
        .consume(consume), .q(q), .issue(issue), .ready(ready),
        .data(data), .fault(bad));
    share selector(.clk(clk), .rst_n(rst_n), .take(take), .data(data),
        .read_en(consume), .x(x), .error(overflow));
    assign fault = bad | overflow;
endmodule
