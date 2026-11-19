// Single-port, single-supply 1024x64 native N7 macro. Contents are not reset.
// Partial writes are serialized by SimdSramBank, not converted into bit writes.
module SimdSramMacro(input clk,input [9:0] ADDRESS,input [63:0] wd,
 input banksel,read,write,output [63:0] dataout);
 TS1N7HSLVTA1024X64M4ZHOCP native(
  .CLK(clk),.CEB(!banksel),.WEB(!write),.A(ADDRESS),.D(wd),.Q(dataout),
  .SD(1'b0),.DSLP(1'b0),.DSLPLV(1'b0),.FADIO(6'b0),.REDENIO(1'b0),
  .SE(1'b0),.DFTBYP(1'b0),.SIC(1'b0),.SID(2'b0),.RTSEL(2'b10),.WTSEL(2'b01),
  .PUDELAY_SD(),.PUDELAY_DSLP(),.SOC(),.SOD());
`ifndef SYNTHESIS
 always @(posedge clk)if(banksel)assert(read^write);
`endif
endmodule
