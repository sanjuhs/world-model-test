// External address sequencer presents a bank number and holds the current
// word address until issue. One synchronous macro receives CEB low.
module feeder(input wire clk,rst_n,valid_address,consume,
              input wire [3:0] bank,
              input wire [1407:0] q,
              output wire [10:0] ceb,
              output wire issue,ready,output wire [95:0] data,
              output wire fault);
    reg [3:0] select;
    always @(posedge clk) begin
        if(!rst_n) select<=0;
        else if(issue) select<=bank;
    end
    assign ceb=~({11{issue}} & (11'b1<<bank));
    wire [127:0] word=q[128*select+:128];
    pack convert(.clk(clk),.rst_n(rst_n),.valid_address(valid_address),
                 .consume(consume),.q(word),.issue(issue),.ready(ready),
                 .data(data),.fault(fault));
endmodule
