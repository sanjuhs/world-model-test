`timescale 1ps/1ps
// Gate-compatible serializer loopback. Warm one window before dumping.
module tb;
    reg tc=0,rc=0,rst_n=0,in_valid=0;
    reg [127:0] in_data=0,fault=0;
    reg [7:0] in_mask=0;
    wire [127:0] tx_data,wire_data,rx_data;
    wire in_ready,rx_valid,rx_start,rx_error,commit;
    always #1000 tc=~tc;
    initial begin #1350; forever #1000 rc=~rc; end
    tx sender(.clk(tc), .*);
    frontend link(.clk(tc), .*);
    rx receiver(.clk(rc), .*);
    integer words=0,frames=0,accepts=0,period,window,i,j,f,n,beat;
    reg [127:0] source[0:1643],expected[0:1631];
    reg [7:0] masks[0:11];
    string mode,vcd,source_name;
    integer quiet;
    always @(posedge rc) if(rst_n) begin
        #20;
        if(rx_error!==0) $fatal(1,"RX rejected at word %d",words);
        if(rx_valid) begin
            if(rx_start!==(words%136==0) || rx_data!==expected[words%1632])
                $fatal(1,"RX mismatch at word %d",words);
            words=words+1;
            if(rx_start) frames=frames+1;
        end
        if(commit) accepts=accepts+1;
    end
    initial begin
        if(!$value$plusargs("mode=%s",mode)) mode="random";
        if(!$value$plusargs("period=%d",period)) period=0;
        quiet=mode=="quiet";
        if(quiet) source_name="random"; else source_name=mode;
        $readmemh({source_name,".rom"},expected);
        $readmemh({source_name,".mask"},masks);
        $readmemh({source_name,".wire"},source);
        if(period==0) period=138;
        if(period<138) $fatal(1,"period must be at least 138 or zero");
        window=12*period;
        repeat(7) @(posedge tc);
        #100; rst_n=1;
        for(i=0;i<2*window;i=i+1) begin
            @(negedge tc);
            if(i==window && quiet) begin
                in_valid=0; in_data=0; in_mask=0;
                repeat(12) @(negedge tc);
            end
            if(i==window && $value$plusargs("vcd=%s",vcd)) begin
                $dumpfile(vcd); $dumpvars(0,sender,receiver);
            end
            j=i%(3*period);
            in_valid=(j<414) && !(quiet && i>=window);
            f=3*((i%window)/(3*period))+j/138;
            beat=j%138;
            n=f*137+(beat==0?0:beat-1);
            in_data=in_valid?source[n]:0;
            in_mask=in_valid?masks[f]:0;
            @(posedge tc);
            if(in_ready!==(in_valid && beat!=0)) $fatal(1,"handshake %d",i);
        end
        @(negedge tc); in_valid=0; in_data=0; in_mask=0;
        $display("WINDOW mode=%s period=%0d cycles=%0d payload_bits=%0d escapes=0",mode,period,window,quiet?0:208896);
        repeat(8) @(posedge rc); #100;
        if(words!=(quiet?1632:3264) || frames!=(quiet?12:24) || accepts!=frames) $fatal(1,"totals");
        $display("PASS mode=%s words=%0d frames=%0d commits=%0d",mode,words,frames,accepts);
        $finish;
    end
endmodule
