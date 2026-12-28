`timescale 1ps/1ps
module tb;
    localparam W = `WIDTH;
    reg clk = 0, rst_n = 0, in_valid = 0;
    reg [8*W-1:0] in_data = 0;
    wire in_ready, tx_clk, out_valid, frame_error;
    wire [W-1:0] tx_data;
    wire [8*W-1:0] out_data;
    wire #120 rx_clk = tx_clk;
    wire [W-1:0] #145 rx_data = tx_data;
    always #500 clk = ~clk;
`ifdef RTL
    reader #(.LANES(W)) dut (.*);
`else
    reader dut (.*);
`endif
    reg [63:0] words [0:1023];
    string tag, vcd;
    integer slot, phase, lane, active, credit, received;
    reg occupied;
    reg [8*W-1:0] sent;
    reg [W-1:0] expected_tx;
    initial begin
        if (!$value$plusargs("tag=%s",tag)) tag="random";
        $readmemh({tag, ".hex"},words);
        credit=0;
        active=0;
        received=0;
        repeat (4) @(negedge clk);
        #200;
        if(out_valid !== 0 || tx_data !== 0 || frame_error !== 0 || out_data !== 0)
            $fatal(1,"Reset failed");
        rst_n=1;
        #50;
        if ($value$plusargs("vcd=%s",vcd)) begin
            $dumpfile(vcd);
            $dumpvars(0,dut);
        end
        for (slot=0; slot<512; slot=slot+1) begin
            credit=credit+425;
            occupied=credit>=512;
            if (occupied) credit=credit-512;
            if (in_valid !== occupied) $fatal(1,"Schedule");
            sent=in_data;
            for (phase=0; phase<10; phase=phase+1) begin
                if (phase==1 && slot<511) begin
                    in_valid=(credit+425>=512);
                    if (in_valid) in_data={(W/8){words[active+occupied]}};
                end
                if(in_ready !== (phase==0)) $fatal(1,"Ready");
                expected_tx=0;
                if (occupied && phase==1) expected_tx={W{1'b1}};
                if (occupied && phase>=2)
                    for(lane=0; lane<W; lane=lane+1)
                        expected_tx[lane]=sent[8*lane+phase-2];
                @(posedge clk);
                #50;
                if(tx_clk !== 0 || tx_data !== expected_tx)
                    $fatal(1,"Bad TX, slot %0d phase %0d",slot,phase);
                @(negedge clk);
                #250;
                if(tx_clk !== 1 || frame_error !== 0 || out_valid !== (phase==9 && occupied))
                    $fatal(1,"RX control");
                if(out_valid) begin
                    if(out_data !== sent || ^out_data === 1'bx) $fatal(1,"RX word mismatch");
                    received=received+1;
                end
            end
            active=active+occupied;
        end
        if(active!=425 || received!=425) $fatal(1,"Count");
        $display("PASS lanes=%0d tag=%s slots=512 received=%0d verified_bits=%0d",
                 W,tag,received,received*8*W);
        $finish;
    end
endmodule
