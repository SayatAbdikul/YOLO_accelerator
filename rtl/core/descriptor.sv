//============================================================================
// descriptor.sv — combinational unpack of one 48-byte command record (doc 09).
//
// The Phase-1 compiler emits a stream of fixed-size descriptor records (one per
// Tier-1 op) into descriptor RAM; this module is the RTL twin of
// sw/argus/descriptor.py `Descriptor.unpack` — it slices a 384-bit record into
// the typed fields the sequencer FSM consumes. The bit layout is a FLAT
// LSB-first packing of the FIELDS list (declaration order), NOT word-aligned;
// 311 bits are used, [383:311] are reserved for v0.x growth. Pure combinational
// (a fan-out of constant part-selects) — keep BIT OFFSETS in lockstep with
// descriptor.py FIELDS; change only by bumping FORMAT_VERSION in both.
//
//   FIELDS (name : bits @ lsb-offset):
//     op4@0  cin12@4  cout12@16  hin12@28  win12@40  hout12@52  wout12@64
//     k3@76  stride2@79  pad2@81  dilation2@83  act_lut_sel2@85
//     tile_h8@87  tile_w8@95  tile_c8@103  flags8@111
//     in_addr32@119  in_addr2_32@151  w_addr32@183
//     out_addr32@215  bias_addr32@247  req_addr32@279        (= 311 bits)
//
// `op` decodes to argus_pkg::op_e; flags bits per descriptor.py FLAG (LAST_LAYER
// bit0, IRQ_ON_DONE bit1, HAS_RESIDUAL bit2, HAS_CONCAT2 bit3, IS_OUTPUT bit4).
//============================================================================
module descriptor
  import argus_pkg::*;
#(
  parameter int REC_BITS = 384            // 48 bytes
)(
  input  logic [REC_BITS-1:0] rec,
  // ---- geometry ----
  output logic [3:0]   op,                // op_e (CONV/MAXPOOL/...)
  output logic [11:0]  cin,
  output logic [11:0]  cout,
  output logic [11:0]  hin,
  output logic [11:0]  win,
  output logic [11:0]  hout,
  output logic [11:0]  wout,
  output logic [2:0]   k,                 // square kernel size
  output logic [1:0]   stride,
  output logic [1:0]   pad,
  output logic [1:0]   dilation,
  output logic [1:0]   act_lut_sel,
  // ---- tiling hints ----
  output logic [7:0]   tile_h,
  output logic [7:0]   tile_w,
  output logic [7:0]   tile_c,
  output logic [7:0]   flags,
  // ---- external base addresses (byte/word per memmap; sequencer scales) ----
  output logic [31:0]  in_addr,
  output logic [31:0]  in_addr2,
  output logic [31:0]  w_addr,
  output logic [31:0]  out_addr,
  output logic [31:0]  bias_addr,
  output logic [31:0]  req_addr
);
  // LSB bit-offsets — MUST match descriptor.py FIELDS declaration order.
  localparam int O_OP   = 0;
  localparam int O_CIN  = 4;
  localparam int O_COUT = 16;
  localparam int O_HIN  = 28;
  localparam int O_WIN  = 40;
  localparam int O_HOUT = 52;
  localparam int O_WOUT = 64;
  localparam int O_K    = 76;
  localparam int O_STR  = 79;
  localparam int O_PAD  = 81;
  localparam int O_DIL  = 83;
  localparam int O_ALS  = 85;
  localparam int O_TH   = 87;
  localparam int O_TW   = 95;
  localparam int O_TC   = 103;
  localparam int O_FLG  = 111;
  localparam int O_INA  = 119;
  localparam int O_INA2 = 151;
  localparam int O_WA   = 183;
  localparam int O_OUTA = 215;
  localparam int O_BA   = 247;
  localparam int O_RA   = 279;
  localparam int O_RSVD = 311;             // [383:311] reserved

  assign op          = rec[O_OP   +: 4];
  assign cin         = rec[O_CIN  +: 12];
  assign cout        = rec[O_COUT +: 12];
  assign hin         = rec[O_HIN  +: 12];
  assign win         = rec[O_WIN  +: 12];
  assign hout        = rec[O_HOUT +: 12];
  assign wout        = rec[O_WOUT +: 12];
  assign k           = rec[O_K    +: 3];
  assign stride      = rec[O_STR  +: 2];
  assign pad         = rec[O_PAD  +: 2];
  assign dilation    = rec[O_DIL  +: 2];
  assign act_lut_sel = rec[O_ALS  +: 2];
  assign tile_h      = rec[O_TH   +: 8];
  assign tile_w      = rec[O_TW   +: 8];
  assign tile_c      = rec[O_TC   +: 8];
  assign flags       = rec[O_FLG  +: 8];
  assign in_addr     = rec[O_INA  +: 32];
  assign in_addr2    = rec[O_INA2 +: 32];
  assign w_addr      = rec[O_WA   +: 32];
  assign out_addr    = rec[O_OUTA +: 32];
  assign bias_addr   = rec[O_BA   +: 32];
  assign req_addr    = rec[O_RA   +: 32];

  // Reserved bits are intentionally unused in v0 hardware.
  // verilator lint_off UNUSED
  wire [REC_BITS-1:O_RSVD] rsvd_unused = rec[REC_BITS-1:O_RSVD];
  // verilator lint_on UNUSED
endmodule
