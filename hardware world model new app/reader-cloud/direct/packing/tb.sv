`timescale 1ps/1ps
module tb;
    reg clk=0,rst_n=0,start=0;
    reg [6:0] wait_slots=0;
    reg [2:0] in_valid=0;
    reg [179:0] in_word=0;
    wire [64:0] out_word;
    wire out_valid,out_last,busy,fault;
    packer dut(.*);
    always #3000 clk=~clk;
    integer seed=44717,i,n,emitted=0,edges=0;
    reg [64:0] prior;
    reg count=0;
    string mode;
    integer period,wait_cycles;
    task reset;
        begin
            rst_n=0;
            start=0;
            in_valid=0;
            repeat(3) @(negedge clk);
            if(out_valid!==0 || busy!==0 || fault!==0) $fatal(1,"reset");
            rst_n=1;
        end
    endtask
    task vector(input integer id,input integer dwell,input integer skew,input integer bad);
        integer cycle,lane,delay,k,j,y;
        reg [59:0] word;
        reg [64:0] expected [0:23];
        reg valid;
        begin
            for(cycle=0;cycle<period;cycle=cycle+1) begin
                #400;
                start=(cycle==0 || (cycle==12 && bad==2));
                wait_slots=dwell;
                in_valid=0;
                for(lane=0;lane<3;lane=lane+1) begin
                    delay=skew ? (id+lane)%3 : 0;
                    k=cycle-delay;
                    if(k>=0 && k<8 && !(bad==1 && lane==1 && k==7)) begin
                        in_valid[lane]=1;
                        word={$random(seed),$random(seed)};
                        if(mode=="small") word={{44{word[15]}},word[15:0]};
                        if(mode=="zeros") word=0;
                        if(id<0) word=lane==1 ? 60'h800000000000000 : (lane*8+k);
                        in_word[60*lane+:60]=word;
                        expected[8*lane+k]={{5{word[59]}},word};
                    end
                end
                if(bad==3 && cycle==8) in_valid[2]=1;
                @(negedge clk);
                y=cycle-(10+dwell);
                valid=(y>=0 && y<24);
                if(bad==0) begin
                    if(fault!==0 || out_valid!==valid || out_last!==(y==23) || busy!==(y<23))
                        $fatal(1,"state at %0d, word %0d",cycle,y);
                    if(valid && expected[y]!==out_word)
                        $fatal(1,"word %0d, %h != %h", y, out_word, expected[y]);
                    if(count) begin
                        if(valid) emitted=emitted+1;
                        for(j=0;j<65;j=j+1) edges=edges+(out_word[j]!=prior[j]);
                        prior=out_word;
                    end
                end
            end
            if(bad!=0 && fault!==1) $fatal(1,"fault %0d",bad);
        end
    endtask
    initial begin
        if(!$value$plusargs("mode=%s",mode)) $fatal(1,"missing mode");
        if (!$value$plusargs("period=%d",period)) period=196;
        if (!$value$plusargs("wait=%d",wait_cycles)) wait_cycles=114;
        if (mode=="late" && (wait_cycles>114 || wait_cycles+34>period)) $fatal(1,"wait");
        if(mode=="test") begin
            for(i=1;i<=4;i=i+1) begin
                reset();
                vector(0,i==4?115:0,0,i);
            end
            reset();
            vector(-1,0,0,0);
            vector(1,114,1,0);
            vector(2,0,1,0);
            vector(3,53,0,0);
            $display("PASS,test");
        end else begin
            reset();
            vector(0,0,1,0);
            prior=out_word;
            count=1;
            if($test$plusargs("dump")) begin
                $dumpfile({mode,".vcd"});
                $dumpvars(0,dut);
            end
            if(mode=="quiet") begin
                repeat(4*period) begin
                    @(negedge clk);
                    if(busy || out_valid || fault) $fatal(1,"quiet");
                end
            end else begin
                for(i=1;i<=4;i=i+1) begin
                    if(mode=="late") vector(i,wait_cycles,1,0);
                    else if(mode=="aligned") vector(i,0,0,0);
                    else vector(i,0,1,0);
                end
            end
            if(emitted!=(mode=="quiet"?0:96)) $fatal(1,"word count");
            $display("PASS,%s,%0d,%0d,%0d",mode,4*period,emitted,edges);
        end
        $finish;
    end
endmodule
