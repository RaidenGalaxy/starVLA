// Dynamic F2 regression: normalization must be recomputed when product
// mantissas cross a leading-bit boundary. No force or initialization of DUT.
`timescale 1ps/1fs
module Fp2Portability;
 logic clock=0,ce=1;
 logic [31:0] a=0,b=0;
 wire [31:0] result;wire [4:0] flags;
 SimdFpF232 dut(.clock(clock),.ce(ce),.a(a),.b(b),.c(32'b0),
  .op(3'd0),.result(result),.flags(flags));
 task tick;
  #500;clock=1;#500;clock=0;
 endtask
 initial begin
  tick();a=32'hc0c00000;b=32'h3f000000;
  tick();b=32'hc0c00000;
  tick();a=0;b=0;
  tick();
  assert(result===32'h42100000 && flags===0)else $fatal(1,"dynamic F2 normalization failed");
  $display("SIMD_PORTABILITY_PASS");$finish;
 end
endmodule
