`timescale 1ps/1ps
module tb;
    localparam W = `WIDTH;
    reg tx_fast=0, rx_fast=0, tx_word=0, tx_rst_n=0, rx_rst_n=0;
    reg in_valid=1, rx_valid=0;
    reg [W*8-1:0] in_data=0;
    wire [W*8-1:0] out_data;
    wire [W-1:0] tx_even,tx_odd;
    reg [W-1:0] rx_even=0,rx_odd=0;
`ifdef RTL
    reader #(.LANES(W)) dut (.*);
`else
    reader dut (.*);
`endif
    reg [63:0] words [0:1023];
    reg [W-1:0] first_edge,second_edge,serialized;
    reg [W*8-1:0] expected;
    string tag,vcd;
    integer k,lane,used,phase,s,received,launched;
    function automatic [W*8-1:0] payload(input integer number);
        integer index;
        begin
            index = (number + 640) % 640;
            payload = index < used ? {(W/8){words[index]}} : 0;
        end
    endfunction
    initial begin
        if (!$value$plusargs("tag=%s",tag)) $fatal(1,"Missing traffic");
        if (!$value$plusargs("used=%d",used)) $fatal(1,"Missing duty");
        $readmemh({tag,".hex"},words);
        launched=0;
        received=0;
        // Four priming words precede an exact 640-word measurement window.
        for(k=-25; k<=2562; k=k+1) begin
            phase=(k+6400)%4;
            s=(k+6400)/4-1600;
            tx_rst_n=(k>=-17);
            rx_rst_n=(k>=-14);
            if (phase==3 && k>=-17) begin
                in_valid=(((s+641)%640)<used);
                if(in_valid) in_data=payload(s+1);
            end
            rx_valid=(k>=-14 && (((k+5118)/4)%640)<used);
            if(k==0 && $value$plusargs("vcd=%s",vcd)) begin
                $dumpfile(vcd);
                $dumpvars(0,dut);
            end
            // Sample the assembled previous word before its first pair is overwritten.
            if(phase==2 && k>=6 && s-1<used) begin
                if (out_data !== payload(s-1) || ^out_data === 1'bx)
                    $fatal(1,"RX mismatch at word %0d",s-1);
                received=received+1;
            end
            #400;
            // Ideal external DDR macro registers the previous pair, serializes
            // even then odd, and hands both back at the next fast edge.
            first_edge=tx_even;
            second_edge=tx_odd;
            serialized=first_edge;
            rx_fast=1; tx_fast=1;
            if(phase==3) tx_word=1;
            if(phase==1) tx_word=0;
            #100;
            rx_even=serialized;
            if(k>=0 && k<2560) begin
                expected=payload(s);
                for(lane=0;lane<W;lane=lane+1)
                    if ({tx_odd[lane],tx_even[lane]} !== expected[lane*8+2*phase +: 2])
                        $fatal(1,"TX mismatch at word %0d pair %0d lane %0d",s,phase,lane);
                if(s<used) launched=launched+2*W;
            end
            #900;
            tx_fast=0; rx_fast=0; serialized=second_edge;
            #100; rx_odd=serialized;
            #500;
        end
        if(launched!=used*8*W || received!=used) $fatal(1,"Bad counts");
        $display("PASS lanes=%0d traffic=%s used=%0d received=%0d bits=%0d",
                 W,tag,used,received,launched);
        $finish;
    end
endmodule
