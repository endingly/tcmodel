// Common S3 input, independent root outputs. Valid pipeline shared by the eight lanes.
module probe(
    input clk, reset, in_valid,
    input [509:0] six, input [3:0] flags,
    output [35:0] root [0:5], output [5:0] ready,
    output [6:0] raw_a,raw_c,corrected_a,corrected_c,
    output [84:0] total_a,total_c, output [334:0] payload [0:5]);
  reg [4:0] v;
  always @(posedge clk) v<=reset?5'b0:{v[3:0],in_valid};
  wire [6:0] raw[0:5],actual[0:5];
  wire [84:0] merged[0:5];
  for(genvar i=0;i<6;i=i+1) begin: model
    dot_tail #(.KIND(i)) dut(clk,six,flags,root[i],raw[i],actual[i],merged[i],payload[i]);
    assign ready[i]=v[i==0 ? 4 : (i==1 || i==3) ? 3 : 2];
  end
  assign raw_a=raw[1];
  assign raw_c=raw[2];
  assign corrected_a=actual[1];
  assign corrected_c=actual[2];
  assign total_a=merged[1];
  assign total_c=merged[2];
endmodule
