// Historical baseline adapter, selected explicitly by the ASAP7 technology.
module SimdSramMacro(input clk,input [9:0] ADDRESS,input [63:0] wd,
 input banksel,read,write,output [63:0] dataout);
 srambank_256x4x64_6t122 native(.clk(clk),.ADDRESS(ADDRESS),.wd(wd),
  .banksel(banksel),.read(read),.write(write),.dataout(dataout));
endmodule
