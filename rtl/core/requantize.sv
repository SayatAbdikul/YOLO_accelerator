//============================================================================
// requantize.sv — per-output-channel INT32 -> INT8 requantize (gemmlowp).
//
// Bit-exact mirror of argus.ops.requantize_per_channel:
//     biased = acc + bias                       (folded bias, incl. zp fold)
//     scaled = MBQM(biased, mant, shift=-n)      (M0 * 2^-n, gemmlowp rounding)
//     out    = saturate_int8(scaled + z_out)
//
// Combinational core (one channel's lane). Pipelining for STA is a later
// refinement (doc 02 §2.3: deepen if timing needs). The requant table the
// compiler emits is [bias:int32, M0(mant):int32, n:int32]; this unit consumes
// n directly (n = right shift >= 0, since conv M = s_in*s_w/s_out is in (0,1)).
//============================================================================
module requantize
  import argus_pkg::*;
(
  input  logic signed [ACC_W-1:0]  acc,    // INT32 conv accumulator (pre-bias)
  input  logic signed [BIAS_W-1:0] bias,   // per-channel folded bias
  input  logic signed [MANT_W-1:0] mant,   // M0, Q0.31 multiplier
  input  logic        [N_W-1:0]    n,      // right shift (n = -shift), 0..31
  input  logic signed [31:0]       z_out,  // output zero-point
  output logic signed [7:0]        q_out,  // saturated INT8
  output logic                     ovf     // acc+bias exceeded INT32 (observability)
);
  logic signed [32:0] biased33;            // 33b to detect the (rare) overflow
  logic signed [31:0] biased, scaled, summed, shift_s;

  always @* begin
    // acc + bias in 33b, then narrow to the int32 the golden model assumes.
    biased33 = {acc[ACC_W-1], acc} + {bias[BIAS_W-1], bias};
    biased   = biased33[31:0];
    ovf      = (biased33[32] != biased33[31]);   // sign mismatch => 32b overflow

    shift_s  = -$signed({{(32-N_W){1'b0}}, n});  // shift = -n  (<= 0)
    scaled   = mbqm(biased, mant, shift_s);

    summed   = scaled + z_out;
    if      (summed > I8_MAX) q_out = 8'sd127;
    else if (summed < I8_MIN) q_out = -8'sd128;
    else                      q_out = summed[7:0];
  end
endmodule
