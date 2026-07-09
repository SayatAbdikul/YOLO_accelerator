//============================================================================
// act_lut.sv — 256-entry INT8 -> INT8 programmable activation LUT (doc 02 §4).
//
// Mirrors argus.ops.apply_lut:  y = lut[x + 128].  The (x+128) index is just
// the unsigned interpretation of the INT8 code (flip the sign bit), so the
// table is addressed 0..255 for codes -128..127. One programmable bank here;
// the descriptor's act_lut_sel picks one of four preloaded tables upstream
// (LeakyReLU now, ReLU/ReLU6/SiLU later). Combinational read; physical design
// may register it or map it to a DFFRAM/OpenRAM macro.
//============================================================================
module act_lut
  import argus_pkg::*;
(
  input  logic                    clk,
  input  logic                    load_en,    // write one table entry
  input  logic [7:0]              load_addr,
  input  logic signed [7:0]       load_data,
  input  logic signed [ACT_W-1:0] x,          // INT8 code in
  output logic signed [ACT_W-1:0] y           // INT8 code out
);
  logic signed [7:0] mem [0:255];

  always @(posedge clk)
    if (load_en) mem[load_addr] <= load_data;

  wire [7:0] idx = {~x[ACT_W-1], x[ACT_W-2:0]};   // == x + 128
  assign y = mem[idx];
endmodule
