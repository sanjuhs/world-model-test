// TX word rising edge coincides with the last pair of the PREVIOUS
// word. RX consumer samples on the first edge of the NEXT word.
// TX and RX are separately clocked endpoints, joined only in the TB.
module reader #(parameter LANES = 32) (
    input wire tx_fast, tx_word, tx_rst_n,
    input wire [LANES*8-1:0] in_data,
    input wire in_valid,
    output reg [LANES-1:0] tx_even, tx_odd,
    input wire rx_fast, rx_rst_n, rx_valid,
    input wire [LANES-1:0] rx_even, rx_odd,
    output reg [LANES*8-1:0] out_data
);
    reg [LANES*8-1:0] saved;
    reg [3:0] tx_phase, rx_phase;
    reg active;
    always @(posedge tx_word) begin
        if (in_valid) saved <= in_data;
        active <= in_valid;
    end
    integer i, j, k;
    wire [3:0] select = tx_phase & {4{active}};
    always @(posedge tx_fast) begin
        if (!tx_rst_n) tx_phase <= 4'b1000;
        else tx_phase <= {tx_phase[2:0],tx_phase[3]};
        for (i=0;i<LANES;i=i+1) begin
            tx_even[i] <= |({saved[8*i+6],saved[8*i+4],saved[8*i+2],saved[8*i]} & select);
            tx_odd[i]  <= |({saved[8*i+7],saved[8*i+5],saved[8*i+3],saved[8*i+1]} & select);
        end
    end
    always @(posedge rx_fast) begin
        if (!rx_rst_n) rx_phase <= 4'b0001;
        else rx_phase <= {rx_phase[2:0],rx_phase[3]};
        for (k=0;k<4;k=k+1)
            if (rx_phase[k] && rx_valid)
                for (j=0;j<LANES;j=j+1)
                    out_data[8*j+2*k +: 2] <= {rx_odd[j],rx_even[j]};
    end
endmodule
