//============================================================================
// pe.sv — weight-stationary INT8 MAC processing element (doc 02 §2.3).
//
// One 8x8 signed multiply -> INT32 add -> registered accumulator, plus a
// registered activation pass-through for systolic left->right streaming. The
// weight is loaded once (w_load) and held stationary; partial sums flow
// top->bottom (psum_in from the PE above, psum_out to the PE below). With the
// array's input skew, the descending psum collects one output channel's dot
// product down a column.
//
//   psum_out <= psum_in + a_in * w_reg      (1-stage registered MAC)
//   a_out    <= a_in                        (1-cycle systolic delay)
//============================================================================
module pe
  import argus_pkg::*;
(
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    en,        // advance MAC + activation
  input  logic                    w_load,    // latch w_in into the stationary reg
  input  logic signed [W_W-1:0]   w_in,
  input  logic signed [ACT_W-1:0] a_in,      // activation from the left
  input  logic signed [ACC_W-1:0] psum_in,   // partial sum from above
  output logic signed [ACT_W-1:0] a_out,     // activation to the right (registered)
  output logic signed [ACC_W-1:0] psum_out   // partial sum to below (registered)
);
  logic signed [W_W-1:0]   w_reg;
  logic signed [ACT_W-1:0] a_reg;
  logic signed [ACC_W-1:0] psum_reg;

  // INT8 * INT8 -> fits INT16 (|127*128| = 16256); widened to ACC_W so the
  // accumulate add is full-width (sign-extended product).
  wire signed [ACC_W-1:0] prod = a_in * w_reg;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      w_reg    <= '0;
      a_reg    <= '0;
      psum_reg <= '0;
    end else begin
      if (w_load) w_reg <= w_in;
      if (en) begin
        a_reg    <= a_in;
        psum_reg <= psum_in + prod;   // INT32 accumulate (ABUF bounds the range)
      end
    end
  end

  assign a_out    = a_reg;
  assign psum_out = psum_reg;
endmodule
