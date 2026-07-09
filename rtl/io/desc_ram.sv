//============================================================================
// desc_ram.sv — Phase-4 step 4.4b (part ii): the on-chip descriptor store.
//
// The descriptor stream lives in off-chip memory; `desc_loader` pulls it over
// the GPIO io_link and writes it here, one DW-bit word at a time. The sequencer
// (`seq`) then reads it back a whole 384-bit record at a time, combinationally,
// addressed by `desc_idx` — exactly the port the TB descriptor RAM used to
// present in tb_seq_*. This module replaces that TB RAM with synthesizable
// storage filled by hardware (no per-record software help).
//
// Layout: NDESC records, each REC_BITS = NW*DW bits, stored LSB-word first:
//   record r occupies words [r*NW .. r*NW+NW-1], word 0 = rec[DW-1:0].
// Write port  : word-granular (the loader streams words 0,1,2,3,...).
// Read  port  : record-granular ASYNC (seq needs cur_op the same cycle it drives
//               desc_idx, see seq.sv T_FETCH) — a fan-out of constant slices.
//============================================================================
module desc_ram #(
  parameter int DW       = 128,             // memory-port word width
  parameter int REC_BITS = 384,             // descriptor record width (48 B)
  parameter int NDESC    = 16,              // record capacity
  parameter int IDXW     = 8,               // descriptor-index width (seq side)
  // ---- derived (do not override) ----
  parameter int NW       = REC_BITS / DW,   // words per record (3)
  parameter int WAW      = $clog2(NDESC*NW) // word-address width
)(
  input  logic                clk,
  // ---- word write port (desc_loader) ----
  input  logic                we,
  input  logic [WAW-1:0]      waddr,
  input  logic [DW-1:0]       wdata,
  // ---- record read port (sequencer) : async ----
  input  logic [IDXW-1:0]     raddr,        // descriptor index
  output logic [REC_BITS-1:0] rrec
);
  logic [DW-1:0] mem [0:NDESC*NW-1];

  always @(posedge clk)
    if (we) mem[waddr] <= wdata;

  // async record read: rbase = raddr*NW, then concat NW words (word 0 = LSB).
  // Widths are kept in the WAW domain so Verilator -Wall stays quiet; raddr is
  // always < NDESC in practice, so the [WAW-1:0] narrowing never loses a bit.
  wire [WAW-1:0] rbase = raddr[WAW-1:0] * NW[WAW-1:0];
  genvar gw;
  generate
    for (gw = 0; gw < NW; gw = gw + 1) begin : g_word
      assign rrec[gw*DW +: DW] = mem[rbase + gw[WAW-1:0]];
    end
  endgenerate
endmodule
