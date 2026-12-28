// Storage read alignment and 3-way activation steering on one clock.
// Source address generation and the SRAM macros are outside this layout.
module groupfeed(input wire clk,rst_n,valid_address,
       input wire [2:0] take,input wire [3:0] bank,
       input wire [1407:0] q,output wire [10:0] ceb,
       output wire issue,ready,fault,output wire [287:0] x);
    wire consume,bad,overflow;
    wire [95:0] data;
    feeder f(.clk(clk),.rst_n(rst_n),.valid_address(valid_address),.consume(consume),
        .bank(bank),.q(q),.ceb(ceb),.issue(issue),.ready(ready),.data(data),.fault(bad));
    share s(.clk(clk),.rst_n(rst_n),.take(take),.data(data),.read_en(consume),.x(x),.error(overflow));
    assign fault=bad | overflow;
endmodule
