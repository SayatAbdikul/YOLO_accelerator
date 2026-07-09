//============================================================================
// param_ram.sv — Phase-4 step 4.6: the on-chip per-layer PARAM STORE.
//
// Holds ONE layer's quant/sec parameter block, fetched over the io_link by
// param_loader (mirrors desc_ram/desc_loader). The block is written DW-bit word
// at a time and read back combinationally as the quant/sec SIDEBAND the engines
// consume during the drain — exactly the values the tb_seq_subgraph / tb_argus_e2e
// harness used to inject keyed on desc_idx / cur_oct / sec_in. With this in place
// the chip needs NO harness-driven sideband: every requant/rescale/zero-point
// parameter comes from external memory addressed by the descriptor's req_addr.
//
// Block layout (little-endian i32 words, the FROZEN doc-09 §14 contract):
//   conv : [z_out, za, n_oct, rsvd]            -- 4-word header
//          then per-oc records [bias, M0(mant), n] x (n_oct*16)
//          (oc-tile `cur_oct` selects the 16-channel slice [cur_oct*16 .. +15])
//   concat: [cc_zin0, cc_mant0, cc_sh0, cc_zin1, cc_mant1, cc_sh1, cc_zout]
//          (sec_in selects input 0 / input 1)
//   eltwise:[ea_za, ea_zb, ea_zo, ea_am, ea_bm, ea_om, ea_ash, ea_bsh, ea_osh]
//
// The conv and sec views share the same i32 backing store; only one is consumed
// per layer (use_sec picks the draining engine), so the overlap is harmless.
//============================================================================
module param_ram
  import argus_pkg::*;
#(
  parameter int DW   = 128,                   // io_link / loader word width
  parameter int N    = ARRAY_N,               // engine lanes (oc columns)
  parameter int PD32 = 1024,                  // i32 capacity (covers n_oct<=21)
  // ---- derived (do not override) ----
  parameter int WPB  = DW / 32,               // i32 words per DW word (4)
  parameter int WAW  = $clog2(PD32 / WPB)     // DW-word address width
)(
  input  logic                clk,
  // ---- DW-word write port (param_loader streams words 0,1,2,...) ----
  input  logic                we,
  input  logic [WAW-1:0]      waddr,
  input  logic [DW-1:0]       wdata,
  // ---- sideband selects (from seq / sub-sequencers) ----
  input  logic [11:0]         cur_oct,        // conv per-oc-tile select
  input  logic                sec_in,         // concat per-input select
  // ---- conv quant view ----
  output logic signed [31:0]      z_out,
  output logic signed [ACT_W-1:0] za,
  output logic [N*BIAS_W-1:0]     bias_bus,
  output logic [N*MANT_W-1:0]     mant_bus,
  output logic [N*N_W-1:0]        n_bus,
  // ---- sec rescale view ----
  output logic signed [31:0]  cc_zin, cc_zout, cc_mant, cc_sh,
  output logic signed [31:0]  ea_za, ea_zb, ea_zo,
  output logic signed [31:0]  ea_am, ea_bm, ea_om, ea_ash, ea_bsh, ea_osh
);
  // i32-granular backing store, written 4 i32 per DW word.
  logic [31:0] mem [0:PD32-1];

  integer wi;
  always @(posedge clk)
    if (we)
      for (wi = 0; wi < WPB; wi = wi + 1)
        mem[waddr*WPB + wi] <= wdata[wi*32 +: 32];

  // ---- conv header + per-oc requant slice (combinational, sel cur_oct) ----
  // i32 offset of oc-record o : 4 + o*3 ; oc = cur_oct*16 + c (c = lane 0..N-1).
  integer c;
  integer base;
  always @* begin
    for (c = 0; c < N; c = c + 1) begin
      base = 4 + ({{20{1'b0}}, cur_oct} * 16 + c) * 3;
      bias_bus[c*BIAS_W +: BIAS_W] = mem[base + 0];
      mant_bus[c*MANT_W +: MANT_W] = mem[base + 1];
      n_bus  [c*N_W    +: N_W]     = mem[base + 2][N_W-1:0];
    end
  end
  assign z_out = $signed(mem[0]);
  assign za    = mem[1][ACT_W-1:0];

  // ---- sec rescale view (combinational, sel sec_in for concat) ----
  assign cc_zin  = sec_in ? $signed(mem[3]) : $signed(mem[0]);
  assign cc_mant = sec_in ? $signed(mem[4]) : $signed(mem[1]);
  assign cc_sh   = sec_in ? $signed(mem[5]) : $signed(mem[2]);
  assign cc_zout = $signed(mem[6]);

  assign ea_za  = $signed(mem[0]);
  assign ea_zb  = $signed(mem[1]);
  assign ea_zo  = $signed(mem[2]);
  assign ea_am  = $signed(mem[3]);
  assign ea_bm  = $signed(mem[4]);
  assign ea_om  = $signed(mem[5]);
  assign ea_ash = $signed(mem[6]);
  assign ea_bsh = $signed(mem[7]);
  assign ea_osh = $signed(mem[8]);
endmodule
