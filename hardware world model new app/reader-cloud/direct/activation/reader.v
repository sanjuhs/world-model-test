// One-position version of issued/readpath. Store local chunks in visit
// order. Each chunk is 32 words (512 signed bytes) with 128 consumer beats.
module reader #(parameter NB=1)(
    input wire clk,rst_n,start,put,
    input wire [9:0] waddr, input wire [13:0] trios,
    input wire [4:0] span, input wire [2:0] take,
    input wire [128*NB-1:0] q,
    output wire [NB-1:0] ceb, output wire gweb,
    output wire [7:0] addr, output wire [95:0] x,
    output wire issue,ready,fault, output reg done);
    reg active, pending, wr, poisoned;
    reg [13:0] left;
    reg [4:0] slot, final_slot, off;
    reg [1:0] used, selected;
    reg [2:0] rd;
    reg [127:0] a,b;
    wire [9:0] raddr={slot,off};
    wire [9:0] command=put?waddr:raddr;
    wire [NB-1:0] cs = ~({{(NB-1){1'b0}},(put||issue)} << command[9:8]);

`ifdef DRIVEN
    genvar j;
    generate
        for(j=0;j<NB;j=j+1) begin : enables
            BUFX16H7R en(.A(cs[j]),.Y(ceb[j]));
        end
        for(j=0;j<8;j=j+1) begin : addresses
            BUFX20H7R line(.A(command[j]),.Y(addr[j]));
        end
    endgenerate
    BUFX20H7R gw(.A(!put),.Y(gweb));
`else
    assign addr=command[7:0];
    assign gweb=!put;
    assign ceb=cs;
`endif
    // Two 128-bit registers decouple the synchronous return from consumption.
    // At most two issued/queued words are permitted, including pending.
    assign issue = active && !put && (!used || (used==1 && !pending));
    assign ready = used!=0;
    wire [127:0] response;
    generate
        if(NB==1) assign response=q;
        else if(NB==2) assign response=selected[0]?q[255:128]:q[127:0];
        else assign response=q[128*selected+:128];
    endgenerate
    wire [127:0] current=rd[2]?b:a;
    wire [31:0] newest=current[32*rd[1:0]+:32];
    wire consume,bad;
    share_one history(.clk(clk),.rst_n(rst_n),.take(take),.data(newest),
        .read_en(consume),.x(x),.error(bad));
    wire pop=consume && ready && &rd[1:0];
    assign fault = bad || poisoned;
    always @(posedge clk) begin
        if(!rst_n) begin
            active<=0; pending<=0; used<=0; wr<=0; rd<=0; done<=0;
            slot<=0; off<=0; poisoned<=0;
        end else begin
            done<=0;
            if((start && (active || pending || ready || !span || span>8*NB)) ||
               (put && (active || pending || ready || waddr>=256*NB)) ||
               (consume && !ready)) poisoned<=1;
            if(start && !active) begin
                active<=|trios;
                done<=!trios;
                left<=trios;
                slot<=0;
                off<=0;
                final_slot<=span-1'b1;
            end else if(issue) begin
                off<=off+1'b1;
                if(&off) begin
                    slot<=slot==final_slot ? 0 : slot+1'b1;
                    left<=left-1'b1;
                    if(left==1) begin
                        active<=0;
                        done<=1;
                    end
                end
            end
            if(issue) selected<=slot[4:3];
            pending<=issue;
            if(pending) wr<=!wr;
            if(consume && ready) rd<=rd+1'b1;
            if(pending!=pop) used<=pending?used+1'b1:used-1'b1;
        end
        if(pending && !wr) a<=response;
        if(pending && wr) b<=response;
    end
endmodule

// Same one-cycle skew history as activation/share.v, now 32 bits per stripe.
module share_one(input wire clk,rst_n,input wire [2:0] take,input wire [31:0] data,
    output wire read_en,output wire [95:0] x,output reg error);
    reg [31:0] previous;
    reg [2:0] lag;
    assign read_en=|(take&~lag);
    genvar k;
    generate for(k=0;k<3;k=k+1) begin: consumer
        assign x[32*k+:32]=lag[k]?previous:data;
    end endgenerate
    always @(posedge clk) begin
        if(!rst_n) begin
            lag<=0;
            error<=0;
        end else begin
            if(read_en) previous<=data;
            if(read_en && |(lag&~take)) error<=1;
            lag<=(lag&~take)|({3{read_en}}&(~take|lag));
        end
    end
endmodule
