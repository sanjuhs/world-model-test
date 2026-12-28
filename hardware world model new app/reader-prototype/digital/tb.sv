`timescale 1ps/1ps
module tb;
    reg clk = 0, rst_n = 0, in_valid = 0;
    reg [63:0] in_data = 0;
    wire in_ready, tx_clk, out_valid, frame_error;
    wire [7:0] tx_data;
    wire [63:0] out_data;
    reg [7:0] fault_mask = 0;
    wire #120 rx_clk = tx_clk;
    wire [7:0] #145 rx_data = tx_data ^ fault_mask;
    always #500 clk = ~clk;

    reader dut (
        .clk(clk), .rst_n(rst_n), .in_data(in_data),
        .in_valid(in_valid), .in_ready(in_ready),
        .tx_data(tx_data), .tx_clk(tx_clk),
        .rx_data(rx_data), .rx_clk(rx_clk),
        .out_data(out_data), .out_valid(out_valid), .frame_error(frame_error)
    );

    reg [63:0] words [0:1023];
    string mode, activity, hexdir, vcd;
    integer slots, faults, seed, slot, phase, lane, credit, fault_bit;
    integer accepted, received, headers, mismatches, expected_count;
    reg bad_header, bad_payload, occupied;
    reg [63:0] sent;
    reg [7:0] expected_tx;
    reg [63:0] expected_rx;
    initial begin
        if (!$value$plusargs("mode=%s", mode)) mode = "random";
        if (!$value$plusargs("activity=%s", activity)) activity = "full";
        if (!$value$plusargs("slots=%d", slots)) slots = 512;
        if (!$value$plusargs("faults=%d", faults)) faults = 0;
        if (!$value$plusargs("seed=%d", seed)) seed = 81723;
        if (!$value$plusargs("hexdir=%s", hexdir)) hexdir = ".";
        if (slots <= 0 || (mode != "random" && mode != "correlated"))
            $fatal(1,"Invalid slot count or mode");
        if (activity != "full" && activity != "target" && activity != "idle")
            $fatal(1,"Invalid activity");
        $readmemh({hexdir, "/", mode, ".hex"}, words);
        for (slot = 0; slot < 1024; slot = slot + 1)
            if (^words[slot] === 1'bx) $fatal(1,"Missing data at %d", slot);
        credit = 0;
        accepted = 0;
        received = 0;
        headers = 0;
        mismatches = 0;
        repeat (4) @(negedge clk);
        #200;
        if (in_ready !== 0 || out_valid !== 0 || frame_error !== 0 ||
            tx_data !== 0 || out_data !== 0) $fatal(1,"Reset failed");
        rst_n = 1;
        #50;
        if ($value$plusargs("vcd=%s", vcd)) begin
            $dumpfile(vcd);
            $dumpvars(0, dut);
        end
        in_valid = activity == "full";
        if (in_valid) in_data = words[0];
        for (slot = 0; slot < slots; slot = slot + 1) begin
            credit = (credit + 425) % 512;
            occupied = in_valid;
            sent = in_data;
            // Alternate fault types every eight occupied slots. Randomize
            // the lane and bit. Header bits 0 and 1 are exercised in turn.
            bad_header = faults && occupied && accepted % 16 == 0;
            bad_payload = faults && occupied && accepted % 16 == 8;
            fault_bit = $random(seed) & 63;
            expected_rx = sent;
            if (bad_payload) expected_rx[fault_bit] = ~sent[fault_bit];
            for (phase = 0; phase < 10; phase = phase + 1) begin
                // Offer the next word after the current handshake. Keep it
                // stable throughout all nine backpressured cycles.
                if (phase == 1 && slot + 1 < slots) begin
                    in_valid = activity == "full" ||
                               (activity == "target" && credit + 425 >= 512);
                    if (in_valid) in_data = words[(accepted + occupied) % 1024];
                end
                if (in_ready !== (phase == 0)) $fatal(1,"Invalid ready slot=%d phase=%d",slot,phase);
                expected_tx = 0;
                if (occupied && phase == 1) expected_tx = 8'hff;
                if (occupied && phase >= 2)
                    for (lane = 0; lane < 8; lane = lane + 1)
                        expected_tx[lane] = sent[8*lane + phase - 2];
                fault_mask = 0;
                if ((bad_header && phase == ((accepted / 16) % 2)) ||
                    (bad_payload && phase == (2 + fault_bit % 8)))
                    fault_mask[fault_bit / 8] = 1;
                @(posedge clk);
                #50;
                if (tx_clk !== 0 || tx_data !== expected_tx)
                    $fatal(1,"TX slot=%d phase=%d expected=%h got=%h",slot,phase,expected_tx,tx_data);
                @(negedge clk);
                #250;
                if (tx_clk !== 1 || frame_error !== (bad_header && phase == 1))
                    $fatal(1,"Framing slot=%d phase=%d",slot,phase);
                if (frame_error) headers = headers + 1;
                if (out_valid !== (phase == 9 && occupied && !bad_header))
                    $fatal(1,"RX valid slot=%d phase=%d",slot,phase);
                if (out_valid) begin
                    received = received + 1;
                    if (out_data !== sent) mismatches = mismatches + 1;
                    if (out_data !== expected_rx)
                        $fatal(1,"RX slot=%d expected=%h got=%h",slot,expected_rx,out_data);
                end
            end
            if (occupied) accepted = accepted + 1;
        end
        expected_count = activity == "full" ? slots :
                         activity == "target" ? (425 * slots) / 512 : 0;
        if (accepted != expected_count || received + headers != accepted ||
            headers != (faults ? (accepted + 15)/16 : 0) ||
            mismatches != (faults ? (accepted + 7)/16 : 0))
            $fatal(1,"Scoreboard count error");
        $display("PASS mode=%s activity=%s slots=%0d accepted=%0d received=%0d frame_errors=%0d mismatches=%0d verified_bits=%0d",
                 mode, activity, slots, accepted, received, headers, mismatches, 64*(received-mismatches));
        $finish;
    end
endmodule
