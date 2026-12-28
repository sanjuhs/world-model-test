`timescale 1ps/1ps
// Finite descriptor with a vendor functional memory or a synchronous equivalent.
module run;
    integer kind=0;
    reg clk=0, rst_n=0, start=0, fill=0;
    reg [4:0] first=0,span=0,stride=0;
    reg [11:0] trios=0;
    reg [2:0] take=0;
`ifdef COMPACT
    localparam NB=1;
    wire [11:0] switch_at=(kind==2 || kind==4)?14:0;
`else
    localparam NB=11;
`endif
    wire [128*NB-1:0] q, raw;
    reg [10:0] observed=0;
    wire [NB-1:0] ceb;
    wire [7:0] addr;
    wire done,issue,ready,fault;
    wire [287:0] x;
    reg [127:0] memory [0:2687];
    reg [2:0] schedule [0:547];
    integer ptr=0,words=0,seed=8654,k,i,j,n,read_count=0,done_count=0;
    integer fetched [0:2];
    string label;
    always #3000 clk=~clk;
`ifdef COMPACT
    compact reader(.*);
`else
    readpath reader(.*);
`endif
    genvar bank;
    generate for(bank=0;bank<NB;bank=bank+1) begin: unit
        // At startup, deselected output buses have no defined data.
        // Use zero on unobserved banks, preserving every synchronous response.
        always @(posedge clk) if(!fill && !ceb[bank]) observed[bank]<=1;
        assign q[128*bank+:128]=observed[bank]?raw[128*bank+:128]:128'b0;
        ics55_ecos_sram_256x128_m4 mem(.A(fill?ptr[7:0]:addr),
            .CEB(fill?(ptr[11:8]!=bank):ceb[bank]),.CLK(clk),.D(memory[ptr]),
            .GWEB(!fill),.MAR(4'b0),.MARE(1'b0),.WEB(128'b0),.Q(raw[128*bank+:128]));
    end endgenerate

    function integer ref_addr(input integer idx);
`ifdef COMPACT
        ref_addr=(switch_at!=0 && idx/96>=switch_at?96:0)+idx%96;
`else
        ref_addr=96*((first+(idx/96)*stride)%span)+idx%96;
`endif
    endfunction
    function [31:0] sample(input integer idx);
        sample=memory[ref_addr(idx/4)][32*(idx%4)+:32];
    endfunction
    always @(posedge clk) if (rst_n && !fill) begin
        if(fault!==0) $fatal(1,"controller fault");
        if(done) done_count<=done_count+1;
        if(issue) begin
            if(read_count>=96*trios || addr!==ref_addr(read_count)%256 ||
               ceb!==~({{(NB-1){1'b0}},1'b1} << (ref_addr(read_count)/256))) $fatal(1,"address %0d",read_count);
            read_count<=read_count+1;
        end else if(ceb!=={NB{1'b1}}) $fatal(1,"enable without issue");
        for(j=0;j<3;j=j+1) if(take[j]) begin
            k=3*fetched[j];
            if(x[96*j+:96]!=={sample(k+2),sample(k+1),sample(k)})
                $fatal(1,"data lane %0d index %0d",j,fetched[j]);
            fetched[j]<=fetched[j]+1;
        end
    end
    initial begin
        if(!$value$plusargs("kind=%d",kind)) $fatal(1,"kind");
        if(!$value$plusargs("label=%s",label)) $fatal(1,"label");
        $readmemh("take.hex",schedule);
        for(i=0;i<3;i=i+1) fetched[i]=0;
        // Representative 8B/48 and 14B/96 groups. Twelve warm-up, four metered, four drain trips.
        case (kind)
        0: begin first=0; span=8; stride=0; end
        1: begin first=3; span=8; stride=0; end
        2: begin first=27; span=28; stride=20; end
        3: begin first=7; span=10; stride=6; end
        4: begin first=26; span=27; stride=15; end
        5: begin first=2; span=8; stride=0; end
        default: $fatal(1,"unknown test");
        endcase
`ifdef COMPACT
        span=2;
`endif
        trios=kind==0?0:20;
        for(i=0;i<2688;i=i+1) begin
            memory[i]={$random(seed),$random(seed),$random(seed),$random(seed)};
            if(kind==5) memory[i]=0;
        end
        repeat(4) @(negedge clk);
        rst_n=1;
        fill=1;
        for(i=0;i<96*span;i=i+1) begin
            ptr=i; start=i==96*span-1;
            @(negedge clk);
        end
        start=0; fill=0;
        repeat(2) @(negedge clk);
        if(kind!=0 && ready!==1) $fatal(1,"not primed");
        // Count all gives and responses, including startup and drain. Meter
        // only four trips after twelve trips of warm-up.
        for(n=0;n<2740;n=n+1) begin
            if(n==1644 && $test$plusargs("dump")) begin
                $dumpfile({label,".vcd"});
                $dumpvars(0,reader);
            end
            take=kind==0?0:schedule[n%548];
            @(negedge clk);
`ifdef METER
            if(n==2191) begin
                for(i=0;i<3;i=i+1) if(fetched[i]!=(kind==0?0:2048)) $fatal(1,"meter mismatch");
                $display("WINDOW %s cycles=548",label);
                $finish;
            end
`endif
        end
        take=0;
        repeat(4) @(negedge clk);
        if(read_count!=96*trios || ready!==0 || issue!==0 || done_count!=1 || fault!==0)
            $fatal(1,"incomplete requests %0d done %0d",read_count,done_count);
        for(i=0;i<3;i=i+1) if(fetched[i]!=128*trios) $fatal(1,"replay count");
        $display("FINITE,%s,%0d,%0d,%0d,%0d",label,read_count,fetched[0]*3,done_count,fault);
        $finish;
    end
endmodule
