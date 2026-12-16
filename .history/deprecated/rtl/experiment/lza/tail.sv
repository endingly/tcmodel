// S3 capture through the 36-bit K16 root. Kind 0: baseline, 1: A, 2: C,
// 3: original 7 cycles, 4: original 6 cycles, 5: C without LZA (control).
module csa85(input [84:0] x,y,z, output [84:0] s,c);
  assign s = x ^ y ^ z;
  assign c = ((x&y) | ((x^y)&z)) << 1;
endmodule

module pgk85(input [84:0] x,y, output [84:0] p,g,k);
  assign p=x^y;
  assign g=x&y;
  assign k=~(x|y);
endmodule

// Prefix generate for distances 1 ... 64. Discard carry out of column 84.
module prefix85(input [84:0] p,g, output [84:0] value);
  wire [84:0] pp[0:7] /*verilator split_var*/;
  wire [84:0] gg[0:7] /*verilator split_var*/;
  assign pp[0]=p;
  assign gg[0]=g;
  for (genvar i=0;i<7;i=i+1) begin: level
    assign gg[i+1]=gg[i] | (pp[i] & (gg[i] << (1<<i)));
    assign pp[i+1]=pp[i] & (pp[i] << (1<<i));
  end
  assign value=p^(gg[7]<<1);
endmodule

// Balanced highest-set-bit encoder, empty maps to position zero.
module position85(input [84:0] v, output [6:0] top);
  wire [127:0] bits_in={43'b0,v};
  wire hit[1:255] /*verilator split_var*/;
  wire [6:0] idx[1:255] /*verilator split_var*/;
  for(genvar j=0;j<128;j=j+1) begin: leaf
    assign hit[128+j]=bits_in[j];
    assign idx[128+j]=j[6:0];
  end
  for(genvar j=1;j<128;j=j+1) begin: branch
    assign hit[j]=hit[2*j]|hit[2*j+1];
    assign idx[j]=hit[2*j+1]?idx[2*j+1]:idx[2*j];
  end
  assign top=idx[1];
endmodule

module dot_tail #(parameter integer KIND=0, DUP=0) (
  input clk, input [509:0] six, input [3:0] flags,
  output reg [35:0] root
`ifdef OBSERVE
  ,output [6:0] raw, actual, output [84:0] merged, output [334:0] payload
`endif
);
  localparam LZA=(KIND==1 || KIND==2);
  localparam DIRECT=(KIND==2 || KIND==5);
  // Flags from MSB to LSB: NaN, +Inf, -Inf, all negative zeros.
  reg [509:0] rows;
  reg [3:0] f3;
  always @(posedge clk) begin rows<=six; f3<=flags; end
  wire [84:0] s0,c0,s1,c1,s2,c2,s3,c3;
  csa85 m0(rows[84:0],rows[169:85],rows[254:170],s0,c0);
  csa85 m1(rows[339:255],rows[424:340],rows[509:425],s1,c1);
  csa85 m2(s0,c0,s1,s2,c2);
  csa85 m3(s2,c2,c1,s3,c3);

  wire [84:0] x,y;
  wire [3:0] f4;
  if (DIRECT) begin: joint
    assign x=s3; assign y=c3; assign f4=f3;
  end else begin: s4
    reg [84:0] sx,sy;
    reg [3:0] sf;
    always @(posedge clk) begin sx<=s3; sy<=c3; sf<=f3; end
    assign x=sx; assign y=sy; assign f4=sf;
  end

  wire [84:0] p,g,k,sum;
`ifdef BOUNDARY
  (* keep_hierarchy, keep *)
`endif
  pgk85 primary_pgk(x,y,p,g,k);
  prefix85 cpa(p,g,sum);
  wire [84:0] total;
  wire [3:0] f;
  if (KIND==4) begin: old6
    assign total=sum; assign f=f4;
  end else begin: full_sum
    reg [84:0] q;
    reg [3:0] fq;
    always @(posedge clk) begin q<=sum; fq<=f4; end
    assign total=q; assign f=fq;
  end

  wire sign=total[84];
  wire [84:0] mag=sign ? (~total+85'd1) : total;
  wire [6:0] estimate;
  if (LZA) begin: anticipate
    wire [84:0] lp,lg,lk;
    if (DUP!=0) begin: duplicate
`ifdef BOUNDARY
      (* keep_hierarchy, keep *)
`endif
      pgk85 second_pgk(x,y,lp,lg,lk);
    end else begin: share
      assign lp=p; assign lg=g; assign lk=k;
    end
    wire [6:0] pos,neg;
    position85 positive(lp^((~lk)<<1),pos);
    position85 negative((~lp)^(lg<<1),neg);
    // Only the sign selects between candidates. No CPA bit feeds the encoders.
    reg [6:0] prediction;
    always @(posedge clk) prediction<=sum[84]?neg:pos;
    assign estimate=prediction;
  end else begin: exact
    position85 detect(mag,estimate);
  end

  // Align to bit 84. The true leading one must be in positions 83..85.
  wire [85:0] aligned={1'b0,mag} << (7'd84-estimate);
  wire high=LZA && aligned[85];
  wire low=LZA && !aligned[85] && !aligned[84];
  wire [6:0] top=high?estimate+7'd1:low?estimate-7'd1:estimate;
  wire [84:0] norm=high?aligned[85:1]:low?{aligned[83:0],1'b0}:aligned[84:0];
  wire [7:0] exp={1'b0,top}+8'd79;
  wire [35:0] finite={sign,exp,norm[83:57]};
  wire [37:0] unpacked_root=(f[3] || (f[2] && f[1]))?{32'h7fc00000,6'b0}:
                     (f[2] || f[1])?{f[1],31'h7f800000,6'b0}:
                     f[0]?{32'h80000000,6'b0}:
                     !(|total)?38'b0:{finite,norm[56],|norm[55:0]};
  wire [37:0] r;
  if (KIND==0) begin: split_rne
    reg [37:0] q;
    always @(posedge clk) q<=unpacked_root;
    assign r=q;
  end else assign r=unpacked_root;
  always @(posedge clk) root<=r[37:2]+{35'b0,r[1] && (r[0] || r[2])};
`ifdef OBSERVE
  // Valid data-bit transitions only, excluding S3 and all common control.
  // Last CSA has two tied-off carry bits. No register for exact position.
  assign payload={DIRECT ? 172'b0 : {x,y[84:2],f4},
                  KIND==4 ? 89'b0 : {total,f},
                  KIND==0 ? r : LZA ? {31'b0,estimate} : 38'b0,root};
  assign raw=estimate;
  assign actual=(|total)?top:0;
  assign merged=total;
`endif
endmodule
