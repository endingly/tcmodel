module lane(input wire [15:0] a,b, output wire [21:0] u,v, output wire [5:0] sh,output wire neg);
  wire [4:0] ea = a[14:10], eb=b[14:10];
  wire na = |ea, nb = |eb;
  wire [10:0] ma = {na,a[9:0]}, mb = {nb,b[9:0]};
  wire [4:0] sa = ea - na, sb = eb - nb;
  assign sh = {1'b0,sa}+{1'b0,sb};
  assign neg = a[15] ^ b[15];
  raw_simple mul (.IN1(ma),.IN2(mb),.u(u),.v(v));
endmodule
