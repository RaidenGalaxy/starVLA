`timescale 1ps/1fs
module ArbitrationResetTest;
 logic clock=0,reset=1;
 logic v0=0,v1=0,ready=0;
 wire r0,r1,valid,chosen;
 wire [7:0] data;
 ArbitrationProbe dut(.clock(clock),.reset(reset),
  .io_in_0_valid(v0),.io_in_0_ready(r0),.io_in_0_bits(8'h21),
  .io_in_1_valid(v1),.io_in_1_ready(r1),.io_in_1_bits(8'ha5),
  .io_out_valid(valid),.io_out_ready(ready),.io_out_bits(data),.io_chosen(chosen));
 task tick;
  #500;clock=1;#500;clock=0;
 endtask
 task expect_grant(input bit port);
  #1;
  if($isunknown({valid,chosen,data,r0,r1}))
    $fatal(1,"ARBITER_UNDEFINED_FIRST_GRANT");
  if(valid!==1 || chosen!==port || data!==(port?8'ha5:8'h21))
    $fatal(1,"incorrect round robin grant");
  if(ready && {r1,r0}!==(port?2'b10:2'b01))
    $fatal(1,"multiple or missing accepted producer");
 endtask
 initial begin
  repeat(3) tick();reset=0;v0=1;v1=1;ready=1;
  expect_grant(1);
  for(int n=0;n<32;n++)begin tick();expect_grant(n%2==1);end
  ready=0;repeat(5)begin expect_grant(1);tick();end
  ready=1;expect_grant(1);tick();expect_grant(0);
  reset=1;tick();reset=0;expect_grant(1);
  v1=0;#1;if(valid!==1 || data!==8'h21 || r0!==1)$fatal(1,"single producer 0");
  v0=0;v1=1;#1;if(valid!==1 || data!==8'ha5 || r1!==1)$fatal(1,"single producer 1");
  $display("SIMD_ARBITRATION_RESET_PASS");$finish;
 end
endmodule
