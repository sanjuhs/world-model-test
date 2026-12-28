`timescale 1ns/1ps
// Pulse one scalar per cycle through the synthesized node's RTL interface.
// Calendar, local operand availability and indexed packet stores are ideal.
module replay;
    parameter integer G=48, DIR=-1, R=4096, Q=28, SLOTS=20;
    localparam integer B=(R+23)/24, DEPTH=G*SLOTS*72;
    reg clk=0, rst_n=0;
    reg [64:0] a[0:G-1], b[0:G-1];
    reg [11:0] tag[0:G-1], label[0:G-1];
    reg lv[0:G-1], rv[0:G-1];
    wire [64:0] z[0:G-1];
    wire [11:0] ztag[0:G-1];
    wire valid[0:G-1],bad[0:G-1];
    genvar p;
    generate for (p=0;p<G;p=p+1) begin : node
        hop #(.W(65)) h(.clk(clk),.rst_n(rst_n),.step(1'b1),
           .local_valid(lv[p]),.ring_valid(rv[p]),.local_word(a[p]),.ring_word(b[p]),
           .local_tag(tag[p]),.ring_tag(label[p]),
           .out_word(z[p]),.out_tag(ztag[p]),.out_valid(valid[p]),.mismatch(bad[p]));
    end endgenerate
    // Each buffered packet owns one separate slot. Check slot lifetimes and
    // overlapping requests independently of the schedule generator.
    reg [64:0] mem [0:DEPTH-1];
    reg [11:0] mem_tag [0:DEPTH-1];
    reg used [0:DEPTH-1];
    integer r[0:G-1],c[0:G-1],pos[0:G-1],stop[0:G-1],src[0:G-1];
    integer wslot[0:G-1],wp[0:G-1],wend[0:G-1],wr[0:G-1];
    integer accepted[0:B-1],sent[0:G-1],last[0:G-1],final_out[0:G-1],ix[0:G-1];
    integer total=0,writes=0,reads=0,additions=0,sources=0,delayed=0;
    integer t,k,u,i,j,f,rc,cycles,stamp,kind,id,row,col,num,slot,tail,ok;
    reg [64:0] expected;
    function automatic [64:0] partial(input integer rowid,column,item);
        reg [64:0] magnitude;
        begin
            magnitude=(65'd1<<58)+rowid*307+item*199+column*7777;
            partial=((rowid+item)%2)==0 ? magnitude : -magnitude;
        end
    endfunction
    task automatic next_record;
        begin
            rc=$fscanf(f,"%d %d %d %d %d %d %d %d",stamp,kind,id,row,col,num,slot,tail);
            if(rc!=8) begin
                if(!$feof(f)) $fatal(1,"trace parser");
                stamp=-1;
            end
        end
    endtask
    initial begin
        f=$fopen("schedule.txt","r");
        if(!f || $fscanf(f,"%d",cycles)!=1) $fatal(1,"no schedule");
        for(k=0;k<G;k=k+1) begin
            stop[k]=0; wend[k]=0; lv[k]=0; rv[k]=0; final_out[k]=0; sent[k]=0;
        end
        for(i=0;i<B;i=i+1) accepted[i]=0;
        for(i=0;i<DEPTH;i=i+1) used[i]=0;
        #3; clk=1; #3; clk=0; rst_n=1;
        next_record;
        for(t=0;t<=cycles;t=t+1) begin
            while(stamp==t) begin
                if (kind==0) begin
                    if(t<stop[id]) $fatal(1,"node collision");
                    r[id]=row; c[id]=col; src[id]=slot; pos[id]=0; stop[id]=t+num; last[id]=tail;
                end else begin
                    if(t<wend[id] || slot<0 || slot>=SLOTS) $fatal(1,"write collision");
                    wslot[id]=slot; wp[id]=0; wr[id]=row; wend[id]=t+num;
                end
                next_record;
            end
            for(k=0;k<G;k=k+1) begin
                if(bad[k]!==0 || valid[k]!==sent[k][0]) $fatal(1,"invalid node output %d %d",t,k);
                if(final_out[k]) begin
                    i=ztag[k];
                    if(i>=B || accepted[i]!=ix[k]) $fatal(1,"result order");
                    expected=0;
                    for(j=0;j<Q;j=j+1) expected=expected+partial(i,j,ix[k]);
                    if(expected!==z[k]) $fatal(1,"bad sum %d %d",t,k);
                    accepted[i]=accepted[i]+1; total=total+1;
                end
            end
            // Compute next register inputs before changing any output.
            for(k=0;k<G;k=k+1) begin
                u=(k+G-DIR)%G;
                ok=valid[u] && !final_out[u];
                if(t<wend[k]) begin
                    if(!ok || ztag[u]!==wr[k]) $fatal(1,"missing inbound burst");
                    j=(k*SLOTS+wslot[k])*72+wp[k];
                    if(used[j]!==0) $fatal(1,"overwrite");
                    used[j]=1; mem[j]=z[u]; mem_tag[j]=ztag[u];
                    wp[k]=wp[k]+1; writes=writes+1; ok=0;
                end
                lv[k]=t<stop[k]; rv[k]=0;
                if(lv[k]) begin
                    a[k]=partial(r[k],c[k],pos[k]); tag[k]=r[k];
                    if(src[k]>=0) begin
                        j=(k*SLOTS+src[k])*72+pos[k];
                        if(used[j]!==1 || (t<wend[k] && wslot[k]==src[k]))
                            $fatal(1,"read before stored");
                        rv[k]=1; b[k]=mem[j]; label[k]=mem_tag[j]; used[j]=0; reads=reads+1;
                    end else if(src[k]==-1) begin
                        if(!ok) $fatal(1,"direct input absent");
                        rv[k]=1; b[k]=z[u]; label[k]=ztag[u]; ok=0;
                    end
                    if(rv[k]) additions=additions+1;
                    else sources=sources+1;
                end
                if(ok) $fatal(1,"lost registered result");
            end
            for(k=0;k<G;k=k+1) begin
                final_out[k]=lv[k] && last[k];
                sent[k]=lv[k];
                if(lv[k]) begin ix[k]=pos[k]; pos[k]=pos[k]+1; end
            end
            #3; clk=1; #3; clk=0;
        end
        if(stamp!=-1 || total!=3*R || additions!=total*(Q-1) || sources!=total || writes!=reads)
            $fatal(1,"accounting mismatch");
        for(i=0;i<DEPTH;i=i+1) if(used[i]!==0) $fatal(1,"packet retained");
        $display("PASS,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",G,DIR,R,Q,cycles,total,additions,reads);
        $finish;
    end
endmodule
