// Structural check: one common registered valid + 13-bit batch ID per bank
// of pipeline registers. At most 8192 batches per full resident tile.
module dot_array #(parameter integer KIND=0)(
  input clk,reset,in_valid,input [12:0] in_tag,input [4079:0] six,
  input [31:0] flags,output [287:0] roots,output valid,output [12:0] tag);
  localparam integer D=(KIND==0)?4:((KIND==1 || KIND==3)?3:2);
  for(genvar i=0;i<8;i=i+1) begin: lane
    (* keep_hierarchy *) dot_tail #(.KIND(KIND)) tail(
      .clk(clk),.six(six[510*i+:510]),.flags(flags[4*i+:4]),.root(roots[36*i+:36]));
  end
  reg [D:0] active;
  reg [12:0] tags[0:D];
  always @(posedge clk) begin
    active<=reset?0:{active[D-1:0],in_valid};
    tags[0]<=in_tag;
  end
  for(genvar j=1;j<=D;j=j+1) begin: pipe
    always @(posedge clk) tags[j]<=tags[j-1];
  end
  assign valid=active[D];
  assign tag=tags[D];
endmodule
