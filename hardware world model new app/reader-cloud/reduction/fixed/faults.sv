`timescale 1ps/1ps
// Direct registered loopback. Inject symbol errors after the transmitter.
// Reset each case because the reader latches a fault until reset.
module faults;
    reg clk=0,rst_n=0,in_valid=0;
    always #1000 clk=~clk;
    reg [127:0] in_data=0,damage=0;
    reg [7:0] in_mask=0;
    wire [127:0] tx_data,rx_data;
    wire [127:0] wire_data=tx_data^damage;
    wire in_ready,rx_start,rx_valid,rx_error,commit;
    tx sender(.*);
    rx receiver(.*);
    reg [127:0] source[0:136],expected[0:135];
    reg [7:0] masks[0:0];
    integer words,accepts,changed,b,aborts,first_error,t;
    always @(posedge clk) if(rst_n) begin
        #20;
        if(commit) accepts=accepts+1;
        if(rx_error) begin
            if(!aborts) first_error=t;
            aborts=aborts+1;
        end
        if(rx_valid) begin
            if(rx_data!==expected[words]) changed=changed+1;
            words=words+1;
        end
    end
    task check(input string kind,input integer pos1,bit1,pos2,bit2,
               input integer should_reject,should_change);
        integer j,n;
        begin
            @(negedge clk); rst_n=0; in_valid=0; damage=0;
            repeat(3) @(negedge clk);
            rst_n=1; words=0; accepts=0; changed=0; aborts=0; first_error=-1;
            for(j=0;j<144;j=j+1) begin
                t=j;
                in_valid=(j<138) && !(kind=="abort" && j>=50);
                in_mask=masks[0];
                n=j==0?0:j-1;
                in_data=in_valid?source[n]:0;
                if(kind=="swap" && j==41) in_data=source[41];
                if(kind=="swap" && j==42) in_data=source[40];
                @(posedge clk); #100;
                damage=0;
                if(j==pos1) damage[bit1]=1;
                if(j==pos2) damage[bit2]=1;
                @(negedge clk);
            end
            if(rx_error!==should_reject[0] || accepts!=1-should_reject)
                $fatal(1,"verdict %s %d %d",kind,pos1,bit1);
            if(!should_reject && (words!=136 || changed!=should_change))
                $fatal(1,"payload %s",kind);
            $display("FAULT,%s,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",kind,pos1,bit1,pos2,bit2,
                     words,changed,accepts,first_error);
        end
    endtask
    initial begin
        $readmemh("case.wire",source);
        $readmemh("case.rom",expected);
        $readmemh("case.mask",masks);
        check("clean",-1,-1,-1,-1,0,0);
        for(b=0;b<32;b=b+1) check("header",0,4*b,-1,-1,1,0);
        for(b=0;b<128;b=b+1) begin
            check("payload",47,b,-1,-1,1,0);
            check("trailer",137,b,-1,-1,1,0);
        end
        for(b=1;b<=136;b=b+1) check("each_beat",b,99,-1,-1,1,0);
        // Complement check alone misses the matched change in both copies.
        // Removing the wrong mask from 137 words leaves odd column parity.
        check("both_copies",0,64,0,96,1,0);
        check("different_bits",41,101,42,102,1,0);
        check("same_bit",41,101,42,101,0,2);
        check("swap",-1,-1,-1,-1,0,2);
        check("abort",-1,-1,-1,-1,1,0);
        $display("PASS,faults");
        $finish;
    end
endmodule
