`timescale 1ps/1ps
module meter #(parameter W=32);
    reg clk=0,rst_n=0,step=1,ring_valid=0,local_valid=0;
    reg [W-1:0] ring_word=0, local_word=0;
    reg [11:0] ring_tag=0, local_tag=0;
    wire [W-1:0] out_word;
    wire [11:0] out_tag;
    wire out_valid,mismatch;
`ifdef GATES
    hop dut(.*);
`else
    hop #(.W(W)) dut(.*);
`endif
    always #3000 clk=~clk;
    integer seed=18359,i,j,valid_slots=0,flips=0,tag_flips=0,rises=0;
    string mode;
    reg [W-1:0] expected, prior;
    reg [11:0] expected_tag,prior_tag;
    reg expected_valid=0, expected_error=0;
    task check_slot;
        begin
            if (!rst_n) begin
                expected_valid=0;
                expected_error=0;
            end else if(step) begin
                expected_error=ring_valid && local_valid && ring_tag!=local_tag;
                expected_valid=(ring_valid || local_valid) && !expected_error;
                if(expected_valid) begin
                    expected_tag=ring_valid ? ring_tag : local_tag;
                    expected=(ring_valid ? ring_word : {W{1'b0}})+(local_valid ? local_word : {W{1'b0}});
                end
            end
            @(negedge clk);
            if(out_valid!==expected_valid || mismatch!==expected_error)
                $fatal(1,"slot status at %t",$time);
            if(out_valid && (out_word!==expected || out_tag!==expected_tag))
                $fatal(1,"slot mismatch at %t",$time);
        end
    endtask
    task stimulate(input integer k);
        begin
            #250;
            step=1;
            ring_valid=mode!="inject" && mode!="quiet";
            local_valid=mode!="bypass" && mode!="quiet";
            if(mode=="quarter" && k%4!=0) begin
                ring_valid=0;
                local_valid=0;
            end
            if(ring_valid) begin
                ring_word={$random(seed),$random(seed),$random(seed)};
                ring_tag=k;
            end
            if(local_valid) begin
                local_word={$random(seed),$random(seed),$random(seed)};
                local_tag=k;
            end
            if(mode=="quiet") begin
                ring_word=0; local_word=0; ring_tag=0; local_tag=0;
            end
            if(mode=="inject") begin ring_word=0; ring_tag=0; end
            if(mode=="bypass") begin local_word=0; local_tag=0; end
            if(mode=="small") begin
                ring_word={{(W-16){ring_word[15]}},ring_word[15:0]};
                local_word={{(W-16){local_word[15]}},local_word[15:0]};
            end
            check_slot();
        end
    endtask
    initial begin
        if(!$value$plusargs("mode=%s",mode)) $fatal(1,"missing traffic");
        repeat(4) check_slot();
        rst_n=1;
        ring_word={W{1'b1}}; local_word=1;
        ring_valid=1; local_valid=1;
        check_slot();  // carry out wraps to zero
        step=0; local_tag=2; check_slot();
        step=1; check_slot();  // conflict must invalidate the result
        step=0; local_tag=0; check_slot(); // held error
        step=1; check_slot();
        ring_word=1; local_word={W{1'b1}}; local_valid=0; check_slot();
        ring_valid=0; local_valid=1; check_slot();
        for(i=0;i<16;i=i+1) stimulate(i);
        prior=out_word; prior_tag=out_tag;
        if($test$plusargs("dump")) begin
            $dumpfile({mode,".vcd"});
            $dumpvars(0,dut);
        end
        for(i=0;i<512;i=i+1) begin
            stimulate(i+16);
            if(out_valid) valid_slots=valid_slots+1;
            for(j=0;j<W;j=j+1) begin
                flips=flips+(out_word[j]!=prior[j]);
                rises=rises+(!prior[j] && out_word[j]);
            end
            for(j=0;j<12;j=j+1) tag_flips=tag_flips+(out_tag[j]!=prior_tag[j]);
            prior=out_word; prior_tag=out_tag;
        end
        if(valid_slots!=(mode=="quiet"?0:(mode=="quarter"?128:512))) $fatal(1,"slots");
        $display("PASS,%0d,%s,512,%0d,%0d,%0d,%0d",W,mode,valid_slots,flips,rises,tag_flips);
        $finish;
    end
endmodule
