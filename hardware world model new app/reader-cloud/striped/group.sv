`timescale 1ps/1ps
// 32 staggered storage endpoints, a behavioral four-phase link and the fixed
// unmasking RX. The testbench schedules independent ROM returns in real time.
module group;
    reg clk=0,rc=0,rst_n=0;
    reg [31:0] run=0;
    reg [63:0] rom[0:3359],pin[0:31];
    reg [127:0] golden[0:1631],line[0:1655],fault=0;
    wire [31:0] take;
    wire [127:0] tx_data,wire_data,rx_data;
    wire rx_valid,rx_start,rx_error,commit;
    genvar i;
    generate for(i=0;i<32;i=i+1) begin:g
        gear lane(.clk(clk),.rst_n(rst_n),.run(run[i]),.in_data(pin[i]),.take(take[i]),.tx_data(tx_data[4*i+:4]));
    end endgenerate
    frontend wire_model(.clk(clk),.*);
    rx receiver(.clk(rc),.*);
    always #1000 clk=~clk;
    initial begin #1350; forever #1000 rc=~rc; end
    integer period,delay_ps,flip;
    integer j,k,t,s,off,addr,burst,ops=0,peak=0,seen=0,commits=0,checks=0;
    reg [31:0] wants=0;
    string mode;
    function integer stream(input integer edge_id);
        if(edge_id<0)stream=edge_id;
        else if(edge_id>=12*period || edge_id%(3*period)>=414)stream=-100;
        else stream=(edge_id/(3*period))*414+edge_id%(3*period);
    endfunction
    always @(posedge rc) if(rst_n) begin
        #20;
        if(!flip && rx_error!==0) $fatal(1,"unexpected RX error");
        if(!flip && rx_valid) begin
            if(rx_data!==golden[seen] || rx_start!==(seen%136==0)) $fatal(1,"word %0d",seen);
            seen=seen+1;
        end
        if(commit)commits=commits+1;
    end
    initial begin
        if(!$value$plusargs("mode=%s",mode) || !$value$plusargs("p=%d",period) ||
           !$value$plusargs("delay=%d",delay_ps) || !$value$plusargs("flip=%d",flip)) $fatal(1,"options");
        $readmemh({mode,".packed"},rom);
        $readmemh({mode,".rom"},golden);
        $readmemh({mode,".line"},line);
        repeat(6) @(posedge clk);
        #100 rst_n=1;
        for(t=-30;t<12*period+8;t=t+1)begin
            @(negedge clk);
            j=stream(t);
            k=stream(t+15);
            fault=0;
            if(flip && j==80)fault[77]=1;
            burst=0;
            for(s=0;s<32;s=s+1)begin
                off=s/2;
                run[s]=j>=-off;
                wants[s]=run[s] && (j+off)%16==0;
                if(k>=-off && (k+off)%16==0)begin
                    addr=105*s+(k+off)/16;
                    // Issue on the next rising edge. Address and value are
                    // sampled now by the nonblocking assignment.
                    pin[s]<=#(1000+delay_ps) rom[addr];
                    burst=burst+1;
                end
            end
            if(burst>peak)peak=burst;
            ops=ops+burst;
            @(posedge clk);
            if(take!==wants || burst>2)$fatal(1,"ROM handshake edge %0d",t);
            #50;
            if(tx_data!==(j>=0 ? line[j] : 128'd0))$fatal(1,"launch %0d",t);
            if(j>=0)checks=checks+1;
        end
        if(checks!=1656 || peak!=2 || ops!=3342)$fatal(1,"activity");
        if(flip)begin
            if(rx_error!==1 || commits!=0)$fatal(1,"missed or committed fault");
        end else if(seen!=1632 || commits!=12)$fatal(1,"drain");
        $display("OK,%s,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",mode,period,delay_ps,flip,ops,peak,checks,seen,commits,rx_error);
        $finish;
    end
endmodule
