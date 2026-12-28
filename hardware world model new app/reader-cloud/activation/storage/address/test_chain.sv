`timescale 1ns/1ps
// Replay suffixes of ten real projection schedules through the joined packed
// controller. SRAM is represented by registered responses on selected banks.
module test_chain;
    reg clk=0,rst_n=0,start=0;
    reg [4:0] first,span,stride;
    reg [11:0] trios;
    wire valid_address,issue,done,ready,fault;
    wire [3:0] bank;
    wire [7:0] addr;
    wire [10:0] ceb;
    wire [287:0] x;
    reg [1407:0] q;
    reg [2:0] take=0;
    address_seq sequencer(.*);
    groupfeed reader(.*);
    integer file,scenarios,s,i,j,k,reads=0,delivered=0,stalls=0;
    integer base[0:10], position[0:2];
    integer req, source, total, now;
    wire [11:0] word={bank,addr};
    function automatic [31:0] sample(input integer n);
        sample=(32'hda530000 ^ (s<<16) ^ n);
    endfunction
    always @(posedge clk) begin
        if(issue) begin
            if(!valid_address || req>=96*trios || word!==base[req/96]+(req%96))
                $fatal(1,"unexpected request session %0d at %0d",s,req);
            if(ceb!==~(11'b1<<bank)) $fatal(1,"wrong bank");
            for(k=0;k<4;k=k+1) q[128*bank+32*k+:32]<=sample(4*word+k);
            req=req+1;
            reads=reads+1;
        end else begin
            if(ceb!==11'h7ff) $fatal(1,"idle bank selected");
            if(valid_address) stalls=stalls+1;
        end
        for(k=0;k<3;k=k+1) if(take[k]) begin
            now=position[k];
            source=4*base[now/128]+3*(now%128);
            if(x[96*k+:96]!=={sample(source+2),sample(source+1),sample(source)})
                $fatal(1,"engine %0d mismatch at index %0d",k,now);
            delivered=delivered+1;
            position[k]=now+1;
        end
    end
    task automatic cycle(input [2:0] request);
        begin
            take=request;
            #3; clk=1; #3; clk=0;
            if(fault!==0) $fatal(1,"unexpected starvation or skew");
        end
    endtask
    initial begin
        file=$fopen("trace.txt","r");
        if(!file || $fscanf(file,"%d",scenarios)!=1) $fatal(1,"missing trace");
        cycle(0); rst_n=1;
        for(s=0;s<scenarios;s=s+1) begin
            if($fscanf(file,"%d %d %d %d",first,span,stride,trios)!=4) $fatal(1,"header");
            if(trios>11) $fatal(1,"unexpected length");
            for(j=0;j<trios;j=j+1)
                if($fscanf(file,"%d",base[j])!=1) $fatal(1,"missing base");
            for(j=0;j<3;j=j+1) position[j]=0;
            req=0;
            start=1; cycle(0); start=0; // launch on the last fill edge
            repeat(2) cycle(0);
            total=128*trios;
            for(i=0;i<total;i=i+1) begin
                if(s%2==0) cycle(7);
                else begin
                    if(i%23==0) repeat(8) cycle(0);
                    // Engine 2 trails at each chunk, catching up after word 127.
                    cycle(i%128==0 ? 3 : 7);
                    if(i%128==127) cycle(4);
                end
            end
            for(j=0;j<3;j=j+1)
                if(position[j]!=total) $fatal(1,"length");
            if(req!=96*trios || valid_address || ready) $fatal(1,"drain");
            repeat(4) cycle(0);
        end
        if(stalls==0) $fatal(1,"no backpressure");
        $display("PASS joined sessions=%0d reads=%0d vectors=%0d stalls=%0d",scenarios,reads,delivered,stalls);
        $finish;
    end
endmodule
