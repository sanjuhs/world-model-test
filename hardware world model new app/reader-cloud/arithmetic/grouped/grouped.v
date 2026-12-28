// Broadcast one signed 8-bit activation to eight W4 coefficients.
// All products are sign-extended to twelve bits. Purely combinational.
module grouped(input [7:0] byte_in, input [31:0] coeff, output [95:0] products);
    wire signed [11:0] a={{4{byte_in[7]}},byte_in};
    wire signed [11:0] na=-a;
    wire signed [11:0] a2=a<<<1;
    wire signed [11:0] na2=na<<<1;
    wire signed [11:0] a3=a+a2;
    wire signed [11:0] a5=a+(a<<<2);
    wire signed [11:0] a7=(a<<<3)-a;
    wire [11:0] table_w [0:15];
    assign table_w[0]=0;
    assign table_w[1]=a;
    assign table_w[2]=a2;
    assign table_w[3]=a3;
    assign table_w[4]=a<<<2;
    assign table_w[5]=a5;
    assign table_w[6]=a3<<<1;
    assign table_w[7]=a7;
    assign table_w[8]=na<<<3;
    assign table_w[9]=-a7;
    assign table_w[10]=-(a3<<<1);
    assign table_w[11]=-a5;
    assign table_w[12]=na<<<2;
    assign table_w[13]=-a3;
    assign table_w[14]=na2;
    assign table_w[15]=na;
    genvar i;
    generate for(i=0;i<8;i=i+1) begin: product
        wire [3:0] w=coeff[4*i+:4];
`ifdef TABLE
        // Sixteen multiples once per column, each row selects a product.
        wire [11:0] m=table_w[w];
`elsif BOOTH
        // lo=w0-2*w1, hi=w1+w2-2*w3. hi*4+lo equals signed W4.
        wire [11:0] lo=w[1] ? (w[0]?na:na2) : (w[0]?a:0);
        wire [11:0] hi=(w[2]^w[1]) ? (w[3]?na:a) :
                       w[3] ? (w[2]?0:na2) : (w[2]?a2:0);
        wire [11:0] m=lo+(hi<<2);
`else
        // lo=w0+2*w1, hi=w2-2*w3. Only two nontrivial multiples.
        wire [11:0] lo=w[1] ? (w[0]?a3:a2) : (w[0]?a:0);
        wire [11:0] hi=w[3] ? (w[2]?na:na2) : (w[2]?a:0);
        wire [11:0] m=lo+(hi<<2);
`endif
        assign products[12*i+:12]=m;
    end endgenerate
endmodule
