`timescale 1ps/1ps
module test #(parameter NB=1);
    reg clk=0,rst_n=0,start=0,put=0;
    reg [2:0] take=0;
    reg [9:0] waddr=0;
    reg [13:0] trios=0;
    reg [4:0] span=1;
    reg [127:0] pattern[0:1023];
    reg [2:0] sequence_in[0:195];
    wire [7:0] addr;
    wire [NB-1:0] ceb;
    wire [128*NB-1:0] raw,q;
    wire [95:0] x;
    wire done,ready,fault,issue,gweb;
    always #3000 clk=~clk;
`ifdef RTL
    reader #(.NB(NB)) dut(.*);
`else
    reader dut(.*);
`endif
    reg [NB-1:0] seen=0;
    genvar k;
    generate for(k=0;k<NB;k=k+1) begin : banks
        always @(posedge clk) if(!put && !ceb[k]) seen[k]<=1;
        assign q[128*k+:128]=seen[k]?raw[128*k+:128]:128'd0;
        ics55_ecos_sram_256x128_m4 mem(.A(addr),.CEB(ceb[k]),.CLK(clk),
            .D(pattern[waddr]),.GWEB(gweb),.MAR(4'b0),.MARE(1'b0),.WEB(128'b0),
            .Q(raw[128*k+:128]));
    end endgenerate
    integer rd=0,wr=0,completion=0,ap[0:2],n,a,index,slot_addr;
    integer seed=7653,period,steps,phase,ticks,nw,rd0,wr0,ap0,limit,first,batch,offset;
    integer span_arg,ntrios;
    string mode,takefile;
    wire metering=$test$plusargs("meter");
    always @(posedge clk) if(rst_n) begin
        if(fault!==0) $fatal(1,"unexpected controller error");
        if(gweb!==!put) $fatal(1,"write mode");
        if(issue||put) begin
            slot_addr=put?waddr:(rd%(32*span));
            if(ceb!==~({{(NB-1){1'b0}},1'b1}<<(slot_addr/256)) || addr!==slot_addr%256)
                $fatal(1,"command bank/address mismatch %d",slot_addr);
            if(put && issue) $fatal(1,"one port");
            rd=rd+issue;
            wr=wr+put;
        end else if(ceb!=={NB{1'b1}}) $fatal(1,"spurious issue");
        if(done) completion=completion+1;
        for(a=0;a<3;a=a+1) if(take[a]) begin
            index=ap[a]%(128*span);
            if(x[32*a+:32]!==pattern[index/4][32*(index%4)+:32])
                $fatal(1,"data %s lane=%0d vec=%0d",mode,a,ap[a]);
            ap[a]=ap[a]+1;
        end
    end
    task begin_meter;
        begin
            rd0=rd; wr0=wr; ap0=ap[0];
            if(metering) begin $dumpfile({mode,".vcd"}); $dumpvars(0,dut); end
        end
    endtask
    task end_meter;
        begin
            $display("WINDOW,%s,%0d,%0d,%0d,%0d",mode,ticks,rd-rd0,wr-wr0,ap[0]-ap0);
            if(metering) $finish;
        end
    endtask
    initial begin
        if(!$value$plusargs("mode=%s",mode)) $fatal(1,"mode");
        if(!$value$plusargs("phase=%d",phase)) phase=2;
        if(!$value$plusargs("period=%d",period)) period=mode=="burst"?138:196;
        if(!$value$plusargs("span=%d",span_arg)) span_arg=NB==1?7:NB==2?14:27;
        if(!$value$plusargs("trios=%d",ntrios)) ntrios=35;
        if(mode=="repeat") span_arg=1;
        span=span_arg;
        trios=ntrios;
        if(span==0||span>NB*8||trios!=ntrios) $fatal(1,"descriptor");
        takefile=$sformatf("../../take%0d_%0d.hex",period,phase);
        $readmemh(takefile,sequence_in,0,period-1);
        for(n=0;n<3;n=n+1) ap[n]=0;
        for(n=0;n<1024;n=n+1)
            pattern[n]={$random(seed),$random(seed),$random(seed),$random(seed)};
        repeat(6) @(negedge clk);
        rst_n=1;
        if(mode=="quiet" || mode=="write" || mode=="sparse") begin
            // Only local accepted addresses reach the controller.
            batch=mode=="sparse"?64:32;
            ticks=batch*span;
            repeat(5) @(negedge clk);
            begin_meter();
            for(n=0;n<ticks;n=n+1) begin
                put=mode!="quiet" && n%batch<32;
                waddr=put?32*(n/batch)+n%batch:0;
                @(negedge clk);
            end
            if(rd!=0||wr!=(mode=="quiet"?0:span*32)) $fatal(1,"fill");
            end_meter();
        end else begin
            nw=span*32;
            for(n=0;n<nw;n=n+1) begin
                put=1; waddr=n; start=n==nw-1;
                @(negedge clk);
            end
            start=0; put=0; waddr=0;
            repeat(2) @(negedge clk);
            if(ready!==1) $fatal(1,"prime");
            ticks=period*27;
            first=period*4;
            for(n=0;n<trios*period;n=n+1) begin
                if(n==first) begin_meter();
                take=sequence_in[n%period];
                @(negedge clk);
                if(n==first+ticks-1) end_meter();
            end
            take=0;
            repeat(5) @(negedge clk);
            if(rd!=32*trios || wr!=nw || completion!=1 || ready!==0 || issue!==0)
                $fatal(1,"drain");
            for(n=0;n<3;n=n+1) if(ap[n]!=trios*128) $fatal(1,"consumption");
        end
        $display("PASS,%s,%0d,%0d,%0d,%0d",mode,rd,wr,ap[0],completion);
        $finish;
    end
endmodule
