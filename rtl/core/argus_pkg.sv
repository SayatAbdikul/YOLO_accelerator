//============================================================================
// argus_pkg.sv — shared parameters, opcodes, and the bit-exact fixed-point
// primitives (gemmlowp / TFLite) that every requant / rescale block calls.
//
// The functions srdhm / rdbpot / mbqm are line-for-line equivalents of
// sw/argus/fixed.py — the verified numeric oracle (its self-test pins the
// scalar reference, and dv/unit/tb_fixed pins THIS RTL against exported
// vectors). Keep all three in lockstep; any edit here must stay bit-exact
// with fixed.py.  Opcodes mirror sw/argus/descriptor.py OP (frozen v0).
//============================================================================
package argus_pkg;

  // ---- Array geometry (committed tape-out config, doc 02 §7) -------------
  localparam int ARRAY_N = 16;   // output-channel columns (Tn)
  localparam int ARRAY_K = 16;   // reduction rows (Tk)

  // ---- Datapath widths ---------------------------------------------------
  localparam int ACT_W   = 8;    // INT8 activation
  localparam int W_W     = 8;    // INT8 weight
  localparam int ACC_W   = 32;   // INT32 accumulator / psum
  localparam int MANT_W  = 32;   // Q0.31 requant multiplier M0
  localparam int BIAS_W  = 32;   // per-channel folded bias
  localparam int N_W     = 6;    // requant right-shift n (= -shift), 0..31

  // ---- INT8 / INT32 saturation bounds ------------------------------------
  localparam logic signed [31:0] I8_MIN  = -32'sd128;
  localparam logic signed [31:0] I8_MAX  =  32'sd127;
  localparam logic signed [31:0] I32_MAX =  32'sh7FFF_FFFF;
  localparam logic signed [31:0] I32_MIN =  32'sh8000_0000;

  // ---- Opcodes (mirror sw/argus/descriptor.py OP) ------------------------
  typedef enum logic [3:0] {
    OP_CONV     = 4'd0,
    OP_DWCONV   = 4'd1,   // reserved (no depthwise, decision D8)
    OP_MAXPOOL  = 4'd2,
    OP_UPSAMPLE = 4'd3,
    OP_CONCAT   = 4'd4,
    OP_ELTADD   = 4'd5,
    OP_ACT      = 4'd6,
    OP_SLICE    = 4'd7
  } op_e;

  // ------------------------------------------------------------------------
  // SaturatingRoundingDoublingHighMul (gemmlowp fixedpoint.h).
  // Returns the rounded high-32 bits of 2*a*b, truncating the divide toward
  // zero (NOT a plain arithmetic shift — matches fixed.srdhm_scalar exactly).
  // ------------------------------------------------------------------------
  function automatic logic signed [31:0] srdhm
      (input logic signed [31:0] a, input logic signed [31:0] b);
    logic signed [63:0] a64, b64, ab, nudge, t, q;
    logic               overflow;
    begin
      overflow = (a == I32_MIN) && (b == I32_MIN);
      a64   = {{32{a[31]}}, a};                     // explicit sign-extend to 64b
      b64   = {{32{b[31]}}, b};
      ab    = a64 * b64;                            // exact, |ab| < 2^62
      nudge = (ab >= 0) ?  64'sd1073741824          // +2^30
                        : (64'sd1 - 64'sd1073741824);// 1 - 2^30
      t = ab + nudge;
      if (t >= 0) q =   (t        >>> 31);          // t>=0: trunc == floor
      else        q = -((-t)      >>> 31);          // trunc toward zero
      srdhm = overflow ? I32_MAX : q[31:0];
    end
  endfunction

  // ------------------------------------------------------------------------
  // RoundingDivideByPOT (gemmlowp): round-to-nearest divide by 2^exponent,
  // ties away from zero, with the negative-number threshold bump.
  // ------------------------------------------------------------------------
  function automatic logic signed [31:0] rdbpot
      (input logic signed [31:0] x, input logic signed [31:0] exponent);
    logic [31:0]        mask, remainder, threshold;
    logic signed [31:0] shifted;
    begin
      if (exponent == 0) begin
        rdbpot = x;
      end else begin
        mask      = (32'h1 << exponent) - 32'h1;
        remainder = x & mask;                       // two's-complement low bits
        threshold = (mask >> 1) + ((x < 0) ? 32'h1 : 32'h0);
        shifted   = x >>> exponent;                 // arithmetic (floor)
        rdbpot    = shifted + ((remainder > threshold) ? 32'sd1 : 32'sd0);
      end
    end
  endfunction

  // ------------------------------------------------------------------------
  // MultiplyByQuantizedMultiplier (TFLite). `shift` uses the TFLite sign
  // convention (datasheet n = -shift). Conv requant is the 0<M<1 case so
  // shift<=0 and there is no left shift; the M>=1 / left-shift path (used
  // only by concat/eltwise rescale) is handled with wider intermediates in
  // those units.
  // ------------------------------------------------------------------------
  function automatic logic signed [31:0] mbqm
      (input logic signed [31:0] x, input logic signed [31:0] mant,
       input logic signed [31:0] shift);
    logic signed [31:0] left_x;
    logic signed [31:0] right;
    begin
      left_x = (shift > 0) ? (x <<< shift) : x;
      right  = (shift > 0) ? 32'sd0 : -shift;
      mbqm   = rdbpot(srdhm(left_x, mant), right);
    end
  endfunction

endpackage
