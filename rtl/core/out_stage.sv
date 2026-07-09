//============================================================================
// out_stage.sv — result-path placement for a drained output channel-group.
//
// conv_engine drains one output tile as a stream of N-lane INT8 codes, one
// spatial position per cycle (drain_valid / drain_pos / y_codes). out_stage
// writes that stream into the on-chip output buffer (OBUF, an sram_sp), at
// address
//
//     obuf_waddr = out_base + drain_pos
//
// where `out_base` is the CONCAT PLACEMENT offset (doc 08; doc 02 §4). A
// route/concat layer joins several conv outputs along the channel axis simply by
// giving each producing oc_tile a different `out_base`, so its 16 channels land
// in the right slot of the joined output tensor — concat is an *output-side
// address*, computed for free here, not a data copy. (SLICE is the read-side
// mirror: winform's `ic_plane_base`.) For a plain conv / pool / upsample,
// out_base is just that oc_tile's group base.
//
// This is the hook in the result path where a concat/eltwise output rescale
// (concat_rescale.sv) would later sit between y_codes and the OBUF write. The
// drain datapath in conv_engine is combinational, so y_codes is valid the same
// cycle drain_valid is high; the OBUF registered write captures it on that edge.
// Requires OBUF_AW > POS_W (the position index fits in the buffer address).
//============================================================================
module out_stage #(
  parameter int DW      = 128,           // = N*ACT_W (one position's codes)
  parameter int POS_W   = 7,             // drain_pos width
  parameter int OBUF_AW = 10             // OBUF address width (> POS_W)
)(
  input  logic               drain_valid,
  input  logic [POS_W-1:0]   drain_pos,
  input  logic [DW-1:0]      y_codes,
  input  logic [OBUF_AW-1:0] out_base,    // concat-placement channel-group base
  output logic               obuf_we,
  output logic [OBUF_AW-1:0] obuf_waddr,
  output logic [DW-1:0]      obuf_wdata
);
  wire [OBUF_AW-1:0] pos_ext = {{(OBUF_AW-POS_W){1'b0}}, drain_pos};
  assign obuf_we    = drain_valid;
  assign obuf_waddr = out_base + pos_ext;
  assign obuf_wdata = y_codes;
endmodule
