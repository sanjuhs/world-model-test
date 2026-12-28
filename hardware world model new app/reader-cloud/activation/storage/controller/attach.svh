    // Single-port SRAM pin model. Byte and address order are generated in
    // the testbench. q holds its last value on all unselected banks.
`ifdef UNPACKED
    localparam NB=14, W=96, EVENTS=512, STRIP=16;
`else
    localparam NB=11, W=128, EVENTS=384, STRIP=12;
`endif
    reg [W*NB-1:0] responses=0;
    integer req=0, begin_req=0;
    wire [11:0] addr=((req/STRIP*53+173)%224)*STRIP+(req%STRIP);
    wire [3:0] bank=addr[11:8];
    wire [NB-1:0] ceb;
    wire issue,available;
    wire [287:0] expected_bus;
    wire ref_error;
    // Only the scoreboard sees the ideal unbuffered source.
    share reference(.clk(slow_clk),.rst_n(rst_n),.take(take),.data(data),
                    .read_en(read_en),.x(expected_bus),.error(ref_error));
    groupfeed feeder(.clk(slow_clk),.rst_n(rst_n),.take(take),.x(x),
        .valid_address(1'b1),.bank(bank),.q(responses),.ceb(ceb),
        .issue(issue),.ready(available),.fault(error));
    wire [383:0] stripe_words={act[(req%384)/3*4+3],act[(req%384)/3*4+2],
                               act[(req%384)/3*4+1],act[(req%384)/3*4]};
    wire [W-1:0] reply=W==96 ? act[req%512] : stripe_words[128*(req%3)+:128];
    always @(posedge slow_clk) if(rst_n) begin
        if (ceb!==~({NB{issue}} & ({{(NB-1){1'b0}},1'b1}<<bank))) $fatal(1,"bad enable");
        if (issue) begin
            responses[W*bank+:W]<=mode=="quiet" ? 0 : reply;
            req<=req+1;
        end
        if (read_en && available!==1) $fatal(1,"underflow");
        if (ref_error!==0 || error!==0) $fatal(1,"flag");
    end
