//============================================================================
// maxpool_win.sv — windowed INT8 max reduction (doc 02 §4).
//
// Mirrors the reduction in argus.ops.maxpool_int8: max over a k×k window with
// out-of-bounds (padding) positions presented as INT8_MIN (-128), which is the
// exact -inf sentinel — any in-bounds code >= -128 dominates it. The windowing
// itself (line buffers, stride, k) is address-gen / memory (Phase 3); this is
// the comparator-tree datapath. W = k*k (e.g. 4 for 2×2, 25 for 5×5 SPPF).
//============================================================================
module maxpool_win
  import argus_pkg::*;
#(
  parameter int W = 25
)(
  input  logic [W*ACT_W-1:0]      win,   // W INT8 codes; OOB = INT8_MIN
  output logic signed [ACT_W-1:0] y
);
  localparam int LA = ACT_W;
  integer m;
  logic signed [ACT_W-1:0] cur;
  always @* begin
    cur = 8'sh80;                          // -128 = INT8_MIN
    for (m = 0; m < W; m = m + 1)
      if ($signed(win[m*LA +: LA]) > cur) cur = $signed(win[m*LA +: LA]);
    y = cur;
  end
endmodule
