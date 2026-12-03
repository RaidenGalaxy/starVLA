// SPDX-License-Identifier: Apache-2.0

// Every row is interpreted modulo 2**WIDTH. Carries at the lane boundary
// are discarded, so neighbouring lanes cannot affect one another.
module SimdCarrySaveRows #(
  parameter int WIDTH = 77, ROWS = 3
)(
  input wire [ROWS*WIDTH-1:0] rows,
  output wire [WIDTH-1:0] term0, term1
);
  if (ROWS == 1) begin : single
    assign term0 = rows;
    assign term1 = '0;
  end else if (ROWS == 2) begin : pair
    assign {term1, term0} = rows;
  end else begin : reduce
    localparam int GROUPS = ROWS / 3;
    localparam int REST = ROWS % 3;
    localparam int NEXT = 2 * GROUPS + REST;
    wire [NEXT*WIDTH-1:0] reduced;
    for (genvar i = 0; i < GROUPS; i++) begin : compress
      wire [WIDTH-1:0] a = rows[(3*i)*WIDTH+:WIDTH];
      wire [WIDTH-1:0] b = rows[(3*i+1)*WIDTH+:WIDTH];
      wire [WIDTH-1:0] c = rows[(3*i+2)*WIDTH+:WIDTH];
      assign reduced[(2*i)*WIDTH+:WIDTH] = a ^ b ^ c;
      assign reduced[(2*i+1)*WIDTH+:WIDTH] = ((a & b) | (a & c) | (b & c)) << 1;
    end
    for (genvar i = 0; i < REST; i++) begin : leftover
      assign reduced[(2*GROUPS+i)*WIDTH+:WIDTH] = rows[(3*GROUPS+i)*WIDTH+:WIDTH];
    end
    SimdCarrySaveRows #(.WIDTH(WIDTH), .ROWS(NEXT)) next_level (
      .rows(reduced), .term0(term0), .term1(term1)
    );
  end
endmodule

// Both input modes use the same signed recoder. The caller supplies one
// extension bit per operand, which is zero for an unsigned operand.
module SimdSharedProduct #(
  parameter int BITS = 33, WIDTH = 81
)(
  input wire [BITS-1:0] a, b,
  output wire [WIDTH-1:0] term0, term1
);
  localparam int DIGITS = (BITS+1)/2;
  wire [2*DIGITS:0] digits = {{(2*DIGITS-BITS){b[BITS-1]}}, b, 1'b0};
  wire [BITS+1:0] extended = {{2{a[BITS-1]}}, a};
  wire [(DIGITS+1)*WIDTH-1:0] rows;
  wire [DIGITS-1:0] negative;

  // Bias each signed Booth row into an unsigned one. A single constant
  // correction replaces the repeated sign extension across the full lane.
  function automatic [WIDTH-1:0] sign_correction();
    sign_correction = '0;
    for (int i = 0; i < DIGITS; i++)
      sign_correction = sign_correction - (WIDTH'(1) << (BITS+1+2*i));
  endfunction
  localparam logic [WIDTH-1:0] SIGN_CORRECTION = sign_correction();

  for (genvar i = 0; i < DIGITS; i++) begin : partial
    wire [2:0] code = digits[2*i+:3];
    wire one = code[0] ^ code[1];
    wire two = (code[0] == code[1]) && (code[1] ^ code[2]);
    wire [BITS+1:0] twice = {extended[BITS:0], 1'b0};
    wire [BITS+1:0] multiple = (extended & {(BITS+2){one}}) | (twice & {(BITS+2){two}});
    wire [BITS+1:0] encoded = multiple ^ {(BITS+2){code[2]}};
    assign negative[i] = code[2];
    wire [BITS+1:0] biased = {~encoded[BITS+1], encoded[BITS:0]};
    assign rows[i*WIDTH+:WIDTH] = WIDTH'(biased) << (2*i);
  end
  for (genvar i = 0; i < WIDTH; i++) begin : correction
    if ((i%2 == 0) && (i/2 < DIGITS))
      assign rows[DIGITS*WIDTH+i] = negative[i/2];
    else
      assign rows[DIGITS*WIDTH+i] = SIGN_CORRECTION[i];
  end
  SimdCarrySaveRows #(.WIDTH(WIDTH), .ROWS(DIGITS+1)) reduce (
    .rows(rows), .term0(term0), .term1(term1)
  );
endmodule

module SimdSharedAccumulate #(
  parameter int WIDTH = 77, ROWS = 3, BLOCK = 8,
  parameter bit PREDECODE_LEAD = 1, CSA_CUT = 0
)(
  input wire clock, ce,
  input wire [ROWS*WIDTH-1:0] rows,
  input wire cin, fp_subtract,
  output wire [WIDTH-1:0] sum,
  output wire reverse_magnitude,
  output logic [5:0] leading_zero_count,
  output wire lzc_zeroes
);
  localparam int BLOCKS = (WIDTH+BLOCK-1)/BLOCK;
  localparam int LEVELS = $clog2(BLOCKS);
  localparam int LOWER = 51; // FP32 cancellation uses the lower 2*p+3 bits.
  localparam int LEAD_BLOCKS = (LOWER+BLOCK-1)/BLOCK;
  localparam int INDEX = $clog2(BLOCK);
  wire [WIDTH-1:0] reduced_left, reduced_right, positive;
  logic [WIDTH-1:0] left, right;
  logic cin_q, fp_subtract_q;
  logic [BLOCKS-1:0] generate_q, propagate_q;
  (* keep *) wire [BLOCKS-1:0] g [0:LEVELS], p [0:LEVELS];
  wire [BLOCKS-1:0] carry_zero, carry_selected;
  wire [LEAD_BLOCKS-1:0] nonzero;
  wire [5:0] local_lead [LEAD_BLOCKS];

  SimdCarrySaveRows #(.WIDTH(WIDTH), .ROWS(ROWS)) reduce (
    .rows(rows), .term0(reduced_left), .term1(reduced_right)
  );
  if (CSA_CUT) begin : rows_capture
    always_ff @(posedge clock) if (ce) begin
      left <= reduced_left;
      right <= reduced_right;
    end
  end else begin : direct_rows
    assign left = reduced_left;
    assign right = reduced_right;
  end
  always_ff @(posedge clock) if (ce) begin
    cin_q <= cin;
    fp_subtract_q <= fp_subtract;
  end

  assign g[0] = generate_q;
  assign p[0] = propagate_q;
  for (genvar level = 1; level <= LEVELS; level++) begin : prefix
    for (genvar k = 0; k < BLOCKS; k++) begin : group
      if (k >= (1 << (level-1))) begin
        assign g[level][k] = g[level-1][k] | (p[level-1][k] & g[level-1][k-(1 << (level-1))]);
        assign p[level][k] = p[level-1][k] & p[level-1][k-(1 << (level-1))];
      end else begin
        assign g[level][k] = g[level-1][k];
        assign p[level][k] = p[level-1][k];
      end
    end
  end

  // For an FP subtraction, the two candidate sums are P + ~C and
  // P + ~C + cin. The latter's sign chooses the direction. In the reverse
  // direction ~(P + ~C) is C - P, including when an aligned tail was lost.
  assign reverse_magnitude = fp_subtract_q && positive[76];
  for (genvar k = 0; k < BLOCKS; k++) begin : chunk
    localparam int OFFSET = k * BLOCK;
    localparam int B = ((WIDTH-OFFSET) < BLOCK) ? (WIDTH-OFFSET) : BLOCK;
    wire [B:0] sum0 = {1'b0, left[OFFSET+:B]} + {1'b0, right[OFFSET+:B]};
    wire [B-1:0] sum1 = sum0[B-1:0] + 1'b1;
    logic [B-1:0] low0_q;
    // Recreate the second candidate in parallel with the inter-block
    // carry network. Its first-one metadata still crosses the S1 cut.
    wire [B-1:0] low1_q = low0_q + 1'b1;
    if (CSA_CUT) begin : direct_blocks
      assign low0_q = sum0[B-1:0];
      assign generate_q[k] = sum0[B];
      assign propagate_q[k] = &(left[OFFSET+:B] ^ right[OFFSET+:B]);
    end else begin : blocks_capture
      always_ff @(posedge clock) if (ce) begin
        low0_q <= sum0[B-1:0];
        generate_q[k] <= sum0[B];
        propagate_q[k] <= &sum0[B-1:0];
      end
    end

    if (k == 0) begin
      assign carry_zero[k] = 1'b0;
      assign carry_selected[k] = cin_q;
    end else begin
      assign carry_zero[k] = g[LEVELS][k-1];
      assign carry_selected[k] = carry_zero[k] | (p[LEVELS][k-1] & cin_q);
    end

    assign positive[OFFSET+:B] = carry_selected[k] ? low1_q : low0_q;
    if (OFFSET < 76) begin
      assign sum[OFFSET+:B] = reverse_magnitude
                             ? ~(carry_zero[k] ? low1_q : low0_q)
                             : positive[OFFSET+:B];
    end else begin
      assign sum[OFFSET+:B] = positive[OFFSET+:B];
    end

    if (k < LEAD_BLOCKS) begin : lead
      localparam int N = ((LOWER-OFFSET) < BLOCK) ? (LOWER-OFFSET) : BLOCK;
      // Encode each local carry/sign candidate before the cut. The higher
      // blocks' selected nonzero bits form the S2 priority tree.
      function automatic [INDEX:0] first_one(input logic [N-1:0] bits);
        first_one = '0;
        for (int j = 0; j < N; j++) begin
          if (bits[j]) first_one = {1'b1, INDEX'(j)};
        end
      endfunction
      logic [INDEX:0] pos0, pos1, neg0, neg1;
      if (PREDECODE_LEAD && !CSA_CUT) begin : registered
        always_ff @(posedge clock) if (ce) begin
          pos0 <= first_one(sum0[N-1:0]);
          pos1 <= first_one(sum1[N-1:0]);
          neg0 <= first_one(~sum0[N-1:0]);
          neg1 <= first_one(~sum1[N-1:0]);
        end
      end else begin : parallel_with_carry
        assign pos0 = first_one(low0_q[N-1:0]);
        assign pos1 = first_one(low1_q[N-1:0]);
        assign neg0 = first_one(~low0_q[N-1:0]);
        assign neg1 = first_one(~low1_q[N-1:0]);
      end
      wire [INDEX:0] selected = reverse_magnitude
                                ? (carry_zero[k] ? neg1 : neg0)
                                : (carry_selected[k] ? pos1 : pos0);
      assign nonzero[k] = selected[INDEX];
      assign local_lead[k] = 6'(LOWER-1-OFFSET) - 6'(selected[INDEX-1:0]);
    end
  end

  assign lzc_zeroes = ~|nonzero;
  wire [5:0] lead_terms [LEAD_BLOCKS];
  for (genvar k = 0; k < LEAD_BLOCKS; k++) begin : select_lead
    wire selected;
    if (k == LEAD_BLOCKS-1) assign selected = nonzero[k];
    else assign selected = nonzero[k] && !(|nonzero[LEAD_BLOCKS-1:k+1]);
    assign lead_terms[k] = local_lead[k] & {6{selected}};
  end
  always_comb begin
    leading_zero_count = '0;
    for (int k = 0; k < LEAD_BLOCKS; k++)
      leading_zero_count = leading_zero_count | lead_terms[k];
  end
endmodule
