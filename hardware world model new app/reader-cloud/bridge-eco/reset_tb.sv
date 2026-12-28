`timescale 1ps/1ps
// Test only the bridge input boundary, including earlier-than-legal arrivals.
module reset_tb;
    reg clk=0, slow_clk=0, rst_n=0, rx_valid=0, rx_start=0, rx_error=0;
    reg [127:0] rx_data=0;
    wire [383:0] staged;
    wire [2:0] valid,start;
    wire abort;
    bridge dut(.*);
    always #1000 clk=~clk;
    initial begin #2000; forever begin slow_clk=~slow_clk; #3000; end end

    integer phase, delay, i, k, n, got[0:2], first[0:2];
    integer words=0, data_errors=0, marker_errors=0, idle_high=0, starts=0;
    integer next_slow_ps;
    function automatic [127:0] payload(input integer index);
        payload={32'hc011ec7a,~index,32'h89abcdef,index};
    endfunction
    always @(posedge slow_clk) if (rst_n) begin
        if (abort!==0 || ^valid===1'bx) $fatal(1,"abort or invalid handshake");
        for (k=0;k<3;k=k+1) begin
            // The consumer advances only on valid. Idle start is diagnostic.
            if (valid[k]) begin
                if (got[k]==0) first[k]=staged[128*k+:32];
                if (staged[128*k+:128]!==payload(3*got[k]+k)) data_errors=data_errors+1;
                if (start[k] !== (got[k]%136==0)) marker_errors=marker_errors+1;
                if (start[k]) starts=starts+1;
                got[k]=got[k]+1;
                words=words+1;
            end else if (start[k]) idle_high=idle_high+1;
        end
    end
    task automatic gap(input integer cycles);
        integer j;
        begin
            for (j=0;j<cycles;j=j+1) begin
                rx_valid=0; rx_start=0; rx_data=~rx_data;
                @(negedge clk); #100;
            end
        end
    endtask
    initial begin
        if (!$value$plusargs("phase=%d",phase)) $fatal(1,"need phase");
        if (!$value$plusargs("delay=%d",delay)) $fatal(1,"need delay");
        for (n=0;n<3;n=n+1) begin got[n]=0; first[n]=-1; end
        repeat(12+phase) @(negedge clk);
        #100; rst_n=1;
        // First fast rising edge after release to the next slow rising edge.
        next_slow_ps = (7000-2000*phase)%6000;
        gap(delay);
        for (i=0;i<816;i=i+1) begin
            // 6 physical frames, with a long idle at logical frame boundary.
            if (i && i%136==0) gap(i==408 ? 11 : 1);
            if (i==77 || i==693) gap(1);
            rx_valid=1; rx_start=(i%136==0); rx_data=payload(i);
            @(negedge clk); #100;
        end
        gap(30);
        $display("%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",phase,
                 next_slow_ps,delay,first[0],first[1],first[2],words,starts,idle_high,
                 data_errors,marker_errors,words==816 && data_errors==0 && marker_errors==0 && starts==6);
        $finish;
    end
endmodule

// A separate check with the sibling digital TX and RX already supplied data
// on the very first rising edge after reset. Count slots as the bridge sees them.
module framed_start;
    reg clk=0, rst_n=0;
    wire in_valid=rst_n;
    wire [127:0] in_data=128'h1234;
    wire in_ready, rx_valid, rx_start, rx_error;
    wire [127:0] tx_data, rx_data;
    wire [127:0] wire_data=tx_data;
    tx source(.*);
    rx sink(.*);
    integer phase, blank=0;
    always #1000 clk=~clk;
    initial begin
        if (!$value$plusargs("phase=%d",phase)) $fatal(1,"need phase");
        repeat(12+phase) @(negedge clk);
        #100; rst_n=1;
        repeat(10) @(posedge clk);
        $fatal(1,"missing initial word");
    end
    always @(posedge clk) if (rst_n) begin
        if (rx_error!==0) $fatal(1,"receiver error");
        if (rx_valid===1) begin
            if (rx_start!==1 || rx_data!==in_data || blank!=3) $fatal(1,"startup mismatch");
            $display("PASS framed phase=%0d blank=%0d",phase,blank);
            $finish;
        end else if (rx_valid===0) blank=blank+1;
        else $fatal(1,"unknown valid");
    end
endmodule
