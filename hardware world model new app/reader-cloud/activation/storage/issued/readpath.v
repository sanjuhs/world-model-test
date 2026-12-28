// One descriptor per projection. Launch on the final fill edge.
// done marks the last *issue*. Allow pending returns and consumers to drain.
module readpath(input wire clk,rst_n,start,
    input wire [4:0] first,span,stride,
    input wire [11:0] trios,
    input wire [2:0] take,
    input wire [1407:0] q,
    output wire [10:0] ceb,
    output wire [7:0] addr,
    output wire done,issue,ready,fault,
    output wire [287:0] x);
    wire valid_address;
    wire [3:0] bank;
    address_seq a(.clk(clk),.rst_n(rst_n),.start(start),.issue(issue),
        .first(first),.span(span),.stride(stride),.trios(trios),
        .valid_address(valid_address),.bank(bank),.addr(addr),.done(done));
    groupfeed g(.clk(clk),.rst_n(rst_n),.bank(bank),.q(q),.valid_address(valid_address),
        .take(take),.ceb(ceb),.issue(issue),.ready(ready),.fault(fault),.x(x));
endmodule
