module PeCostStreamBench;
  timeunit 1ps;
  timeprecision 1fs;
  bit clock = 0;
  bit reset;
  bit io_in_valid;
  bit [63:0] io_in_bits_a, io_in_bits_b;
  bit [3:0] io_in_bits_fmt, io_in_bits_ctx, io_readCtx;
  bit [15:0] io_in_bits_mask;
  bit io_in_bits_clear;
  wire io_out_valid;
  wire [4:0] io_out_bits_flags, io_readFlags;
  wire [15:0] io_out_bits_overflow, io_pending;
  wire [511:0] io_readData;
  bit io_seed_valid;
  bit [3:0] io_seed_bits_ctx;
  bit [511:0] io_seed_bits_data;
  bit [4:0] io_seed_bits_flags;
  SimdPE dut (.*);

  initial begin
    string trace;
    int file, n, cycle;
    if (!$value$plusargs("trace=%s", trace)) $fatal(1, "missing trace");
    file = $fopen(trace, "r");
    if (!file) $fatal(1, "could not open trace");
    while (!$feof(file)) begin
      n = $fscanf(file, "%d %d %d %d %d %d %h %h %h %d %d %d %h %h\n",
                  cycle, reset, io_in_valid, io_in_bits_fmt, io_in_bits_ctx,
                  io_in_bits_clear, io_in_bits_mask, io_in_bits_a, io_in_bits_b,
                  io_readCtx, io_seed_valid, io_seed_bits_ctx,
                  io_seed_bits_data, io_seed_bits_flags);
      if (n != 14) $fatal(1, "invalid trace row, fields=%0d", n);
      #499;
      $display("PRE %0d %b %h %h %h",
               cycle, io_out_valid, dut.alu.io_out_bits_data,
               io_out_bits_flags, io_out_bits_overflow);
`ifdef PE_FOUR_STAGE
      $display("SELECT %0d %h", cycle, dut.alu.io_writeSelect);
`endif
      #1;
      clock = 1;
      #499;
      $display("POST %0d %h %h %h", cycle, io_pending, io_readData, io_readFlags);
`ifdef PE_FOUR_STAGE
      $display("VALIDS %0d %b%b%b", cycle, dut.alu.valid_0, dut.alu.valid_1, io_out_valid);
`endif
      #1;
      clock = 0;
    end
    $fclose(file);
    $display("PE_COST_STREAM_COMPLETE");
    $finish;
  end
endmodule
