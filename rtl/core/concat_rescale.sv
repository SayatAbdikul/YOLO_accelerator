//============================================================================
// concat_rescale.sv — one concat/route input lane rescaled to the common output
// scale (doc 02 §4; route layers, CSP/C2f concat).
//
// Bit-exact mirror of one input in argus.ops.concat_rescale:
//   y = saturate_int8( MBQM(x_code - z_in, mant, shift) + z_out )
// where (mant, shift) = quantize_multiplier(s_in / s_out), computed offline.
// M = s_in/s_out may be >= 1 (shift > 0, MBQM left-shift path) — proven in
// tb_fixed. The concat itself (placing lanes at adjacent channel addresses) is
// address-gen; this module is the per-lane rescale compute.
//============================================================================
module concat_rescale
  import argus_pkg::*;
(
  input  logic signed [7:0]  x_code,
  input  logic signed [31:0] z_in,
  input  logic signed [31:0] z_out,
  input  logic signed [31:0] mant,
  input  logic signed [31:0] shift,
  output logic signed [7:0]  y
);
  logic signed [31:0] scaled, outv;
  always @* begin
    scaled = mbqm($signed({{24{x_code[7]}}, x_code}) - z_in, mant, shift);
    outv   = scaled + z_out;
    if      (outv > I8_MAX) y = 8'sd127;
    else if (outv < I8_MIN) y = -8'sd128;
    else                    y = outv[7:0];
  end
endmodule
