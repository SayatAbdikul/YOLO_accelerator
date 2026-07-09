//============================================================================
// sbuf.sv — INT8 secondary-op buffer banks (doc 02 §4; Phase-3 step 4c).
//
// The 8-bit analogue of abuf: one INT8 word per (lane, output position), with a
// 1-word/cycle write port and a combinational read port. It is the "small
// pool/eltwise drain path" buffer the result path needs for the ops that do NOT
// use the MAC array:
//
//   • maxpool — sbuf holds the per-position RUNNING MAX across the KH·KW tap
//     passes. sec_engine computes the new word (first tap loads, later taps
//     max() the streamed column against the stored value) and writes it back;
//     within a pass the write address is unique per cycle (positions stream
//     0..P-1), so the read-modify-write has no hazard — the same position only
//     recurs in the next pass, P+ cycles later. Identical argument to abuf.
//   • eltwise-add — sbuf holds operand A (loaded in sweep 1); sweep 2 reads it
//     back at the streaming column's position to add operand B.
//
// Plain store (no internal accumulate op): sec_engine forms wdata so this module
// stays a generic INT8 bank. Modelled as a flop array (functional + lint);
// physical design maps it to a small 1R1W OpenRAM/DFFRAM bank like abuf.
//============================================================================
module sbuf
  import argus_pkg::*;
#(
  parameter int NLANES = ARRAY_N,        // lanes = array columns (16)
  parameter int PMAX   = 128,            // max output positions
  parameter int AW     = $clog2(PMAX),   // position-address width
  parameter int DW     = ACT_W           // INT8 word per lane
)(
  input  logic                  clk,
  // write port (1 position/cycle when we)
  input  logic                  we,
  input  logic [AW-1:0]         waddr,
  input  logic [NLANES*DW-1:0]  wdata_vec,
  // read port (combinational)
  input  logic [AW-1:0]         raddr,
  output logic [NLANES*DW-1:0]  rdata_vec
);
  localparam int LD = DW;                 // module-local for generate part-selects

  logic signed [DW-1:0] bank [0:NLANES-1][0:PMAX-1];

  integer l;
  always @(posedge clk) begin
    if (we) begin
      for (l = 0; l < NLANES; l = l + 1)
        bank[l][waddr] <= $signed(wdata_vec[l*LD +: LD]);
    end
  end

  genvar g;
  generate
    for (g = 0; g < NLANES; g = g + 1) begin : g_rd
      assign rdata_vec[g*LD +: LD] = bank[g][raddr];
    end
  endgenerate
endmodule
