//============================================================================
// fixed_wrap.sv — combinational test harness exposing argus_pkg's fixed-point
// primitives as module ports so dv/unit/tb_fixed can drive vectors at them.
// Not a synthesis target.
//============================================================================
module fixed_wrap
  import argus_pkg::*;
(
  // SaturatingRoundingDoublingHighMul
  input  logic signed [31:0] sa,
  input  logic signed [31:0] sb,
  output logic signed [31:0] srdhm_o,
  // RoundingDivideByPOT
  input  logic signed [31:0] rx,
  input  logic signed [31:0] rexp,
  output logic signed [31:0] rdbpot_o,
  // MultiplyByQuantizedMultiplier
  input  logic signed [31:0] mx,
  input  logic signed [31:0] mmant,
  input  logic signed [31:0] mshift,
  output logic signed [31:0] mbqm_o
);
  assign srdhm_o  = srdhm(sa, sb);
  assign rdbpot_o = rdbpot(rx, rexp);
  assign mbqm_o   = mbqm(mx, mmant, mshift);
endmodule
