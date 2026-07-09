//============================================================================
// eltwise_add.sv — TFLite reference INT8 scale-aligned elementwise add
// (doc 02 §4; residual add in v4-tiny CSP / v5 / v8).
//
// Bit-exact mirror of argus.ops.eltwise_add_int8 with left_shift = 20:
//   a = (a_code - za) << 20 ;  b = (b_code - zb) << 20
//   raw = MBQM(a, a_mant, a_sh) + MBQM(b, b_mant, b_sh)
//   y   = saturate_int8( MBQM(raw, o_mant, o_sh) + zo )
// The per-tensor multipliers {a,b,o}_{mant,sh} are computed offline by the
// compiler (= quantize_multiplier of sa/2max, sb/2max, 2max/(so·2^20)); all
// three have shift <= 0, and the <<20 keeps the inputs INT32 (|x|<2^28).
//============================================================================
module eltwise_add
  import argus_pkg::*;
(
  input  logic signed [7:0]  a_code,
  input  logic signed [7:0]  b_code,
  input  logic signed [31:0] za,
  input  logic signed [31:0] zb,
  input  logic signed [31:0] zo,
  input  logic signed [31:0] a_mant,
  input  logic signed [31:0] b_mant,
  input  logic signed [31:0] o_mant,
  input  logic signed [31:0] a_sh,
  input  logic signed [31:0] b_sh,
  input  logic signed [31:0] o_sh,
  output logic signed [7:0]  y
);
  localparam int LS = 20;
  logic signed [31:0] a_ext, b_ext, a_s, b_s, raw, outv;
  always @* begin
    a_ext = ($signed({{24{a_code[7]}}, a_code}) - za) <<< LS;
    b_ext = ($signed({{24{b_code[7]}}, b_code}) - zb) <<< LS;
    a_s   = mbqm(a_ext, a_mant, a_sh);
    b_s   = mbqm(b_ext, b_mant, b_sh);
    raw   = a_s + b_s;
    outv  = mbqm(raw, o_mant, o_sh) + zo;
    if      (outv > I8_MAX) y = 8'sd127;
    else if (outv < I8_MIN) y = -8'sd128;
    else                    y = outv[7:0];
  end
endmodule
