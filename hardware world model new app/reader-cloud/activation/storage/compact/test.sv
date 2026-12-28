`timescale 1ns/1ps
module test_compact;
    reg clk=0, rst_n=0, start=0, fill=0;
    reg [2:0] take=0;
    reg [11:0] trios=0, switch_at=0;
    reg [95:0] source[0:255];
    reg [127:0] words[0:191];
    reg [7:0] wr=0;
    wire [7:0] addr;
    wire [127:0] q;
    wire [287:0] x;
    wire issue, ready, done, ceb, fault;
    compact dut(.*);
    always #3 clk=~clk;
    ics55_ecos_sram_256x128_m4 ram(.A(fill ? wr : addr), .CEB(fill ? 1'b0 : ceb),
        .CLK(clk),.D(words[wr]),.GWEB(!fill),.MAR(4'b0),.MARE(1'b0),.WEB(128'b0),.Q(q));
    integer sent[0:2],i,n,cyc,reads,beats,stalls,done_count,expected,split_takes;
    reg expect_done;
    task run(input integer length, input integer cut, input integer pauses);
        begin
            // Every subsequent launch reuses the rings, without another reset.
            take=0; trios=length; switch_at=cut; fill=1;
            for(n=0;n<192;n=n+1) begin
                wr=n; start=(n==191);
                @(posedge clk);
                if(ceb!==1 || issue!==0 || fault!==0 || done!==0) $fatal(1,"bad fill");
                @(negedge clk);
            end
            fill=0; start=0; trios=0; switch_at=0;
            reads=0; beats=0; stalls=0; split_takes=0; done_count=0; expect_done=(length==0);
            for(i=0;i<3;i=i+1) sent[i]=0;
            cyc=0;
            while(beats<384*length || cyc<3) begin
                take=0;
                if (cyc>=2 && beats<384*length) begin
                    if(pauses && (cyc%41<5 || cyc%19==8)) stalls=stalls+1;
                    else if(pauses && sent[0]!=sent[2]) take=3'b100;
                    else if(pauses && (cyc%5==3 || sent[0]==128*length-1)) take=3'b011;
                    else take=3'b111;
                end
                @(posedge clk);
                if(fault!==0 || done!==expect_done || ceb!==~issue)
                    $fatal(1,"unexpected control cycle=%d",cyc);
                if(done) done_count=done_count+1;
                expect_done=0;
                if(issue) begin
                    expected=reads%96 + ((cut!=0 && reads/96>=cut) ? 96 : 0);
                    if(reads>=96*length || addr!==expected[7:0]) $fatal(1,"address %d",reads);
                    reads=reads+1;
                    expect_done=(reads==length*96);
                end
                if(take!=0 && take!=7) split_takes=split_takes+1;
                if(take[0] && ready!==1) $fatal(1,"underflow");
                for(i=0;i<3;i=i+1) if(take[i]) begin
                    expected=sent[i]%128 + ((cut!=0 && sent[i]/128>=cut) ? 128 : 0);
                    if(x[96*i+:96]!==source[expected]) $fatal(1,"word %d engine %d",sent[i],i);
                    sent[i]=sent[i]+1;
                    beats=beats+1;
                end
                cyc=cyc+1;
                if(cyc>length*500+10) $fatal(1,"timeout");
                @(negedge clk);
            end
            take=0;
            if(done_count!=1 || reads!=96*length || fault!==0 || ready!==0 || done!==0 || issue!==0)
                $fatal(1,"final counts");
            for(i=0;i<3;i=i+1) if(sent[i]!=128*length) $fatal(1,"lost final vector");
            $display("PASS,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d", length,cut,pauses,cyc,reads,beats,stalls,split_takes);
        end
    endtask
    initial begin
        $readmemh("source.hex",source);
        $readmemh("packed.hex",words);
        repeat(5) @(negedge clk);
        rst_n=1;
        run(0,0,0);
        run(1,0,0);
        run(4,1,0);
        run(4,4,1);
        run(3,5,1);
        // Dense 8B down projection, 48 groups, descriptor 28.
        run(100,72,1);
        take=3'b111;
        @(negedge clk);
        if (fault!==1) $fatal(1,"missed drained take");
        take=0; @(negedge clk);
        if (fault!==1) $fatal(1,"sticky fault");
        rst_n=0; repeat(3) @(negedge clk);
        if (fault!==0) $fatal(1,"reset");
        $display("PASS underflow retained until reset");
        $finish;
    end
endmodule
