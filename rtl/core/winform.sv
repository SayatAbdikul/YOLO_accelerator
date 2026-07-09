//============================================================================
// winform.sv — Phase-3 window former (im2col-in-hardware) + address generators.
//
// Turns a feature-map tile held in IBUF into the per-pass activation-column
// stream that conv_engine consumes: one 16-lane INT8 column per cycle, in the
// same order argus.ops._im2col flattens output positions (oy outer, ox inner,
// pos = oy*Wout + ox). For a pass (tap=(kh,kw), ic_tile) it emits, per output
// position, the 16 input-channel codes at the windowed source location
//
//     iy = oy*stride + kh*dil - pt      ix = ox*stride + kw*dil - pl
//
// replacing out-of-bounds locations (iy<0 || iy>=Hin || ix<0 || ix>=Win) with a
// runtime pad_value. That single pad input covers BOTH conv (border = activation
// zero-point za) and maxpool windowing (border = INT8_MIN sentinel): the address
// generation is identical, only the fill differs. Two address modes:
//   • WF_CONV : the strided-tap + begin-pad formula above (conv / pool / slice).
//   • WF_UP2  : nearest-neighbour 2x upsample — iy=oy>>1, ix=ox>>1, never OOB.
//
// Channel SLICE (CSP route group) is free: the sequencer just shifts
// ic_plane_base (the word offset to this channel-tile's plane). CONCAT placement
// is an OUTPUT-side address (where drained codes land) and belongs to the
// buffering/DMA step, not here.
//
// IBUF layout (channel-plane-major): word(ic_tile,iy,ix) = ic_plane_base + iy*Win
// + ix, each word = NLANES input channels (lane k = channel ic_tile*16+k). IBUF
// is a synchronous-read SRAM (sram_sp): ib_addr is presented each issuing cycle
// and the addressed word returns RD_LAT cycles later, so the per-position
// {valid,oob,pad,pos,last} decision is pipelined RD_LAT deep to pair every
// emitted column with its own ib_rdata. RD_LAT=1 is the committed config
// (OpenRAM/DFFRAM registered-output read); the pipeline generalises to deeper.
//
// Bit-exact vs ops._im2col for symmetric stride-1, asymmetric SAME stride-2
// (begin+end pad), the maxpool sentinel, and nearest-2x upsample — see
// dv/unit/tb_winform.sv.
//============================================================================
module winform
  import argus_pkg::*;
#(
  parameter int NLANES  = ARRAY_K,   // channels per IBUF word / a_vec lanes (16)
  parameter int IAW     = 16,        // IBUF word-address width
  parameter int COORD_W = 12,        // coordinate / dim port width
  parameter int MAXPOS  = 256,       // max output positions per sweep
  parameter int RD_LAT  = 1,         // IBUF synchronous-read latency (cycles)
  parameter int POSW    = $clog2(MAXPOS)
)(
  input  logic                     clk,
  input  logic                     rst_n,
  // ---- sweep control ----
  input  logic                     start,        // pulse: begin a position sweep
  output logic                     busy,
  // ---- mode + geometry (held stable during a sweep) ----
  input  logic                     mode,         // 0=WF_CONV, 1=WF_UP2
  input  logic [3:0]               kh,           // kernel tap row
  input  logic [3:0]               kw,           // kernel tap col
  input  logic [3:0]               stride,
  input  logic [3:0]               dil,
  input  logic signed [COORD_W-1:0] pt,          // begin pad (top)
  input  logic signed [COORD_W-1:0] pl,          // begin pad (left)
  input  logic [COORD_W-1:0]       Hin,
  input  logic [COORD_W-1:0]       Win,
  input  logic [COORD_W-1:0]       Hout,
  input  logic [COORD_W-1:0]       Wout,
  input  logic [IAW-1:0]           ic_plane_base,// word offset to this channel-tile plane (+slice offset)
  input  logic signed [ACT_W-1:0]  pad_value,    // border fill (za conv / INT8_MIN pool)
  // ---- IBUF read (synchronous SRAM; ib_rdata valid RD_LAT cycles after addr) --
  output logic [IAW-1:0]           ib_addr,
  input  logic [NLANES*ACT_W-1:0]  ib_rdata,
  // ---- activation-column stream out ----
  output logic                     col_valid,
  output logic [POSW-1:0]          col_pos,
  output logic                     col_last,
  output logic [NLANES*ACT_W-1:0]  col_vec
);
  localparam int  WA  = 20;                 // signed arithmetic width
  localparam int  EXT = WA - COORD_W;       // coord zero-extend amount
  localparam logic WF_CONV = 1'b0;
  localparam logic WF_UP2  = 1'b1;

  // ---- output-position sweep (oy outer, ox inner; pos = oy*Wout + ox) -----
  logic               busy_q;
  logic [COORD_W-1:0] oy_q, ox_q;
  logic [POSW-1:0]    pos_q;
  wire                last_pos = (oy_q == Hout - 1'b1) && (ox_q == Wout - 1'b1);
  wire                eol      = (ox_q == Wout - 1'b1);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      busy_q <= 1'b0; oy_q <= '0; ox_q <= '0; pos_q <= '0;
    end else if (start) begin
      busy_q <= 1'b1; oy_q <= '0; ox_q <= '0; pos_q <= '0;
    end else if (busy_q) begin
      if (last_pos) busy_q <= 1'b0;
      if (eol) begin ox_q <= '0; oy_q <= oy_q + 1'b1; end
      else           ox_q <= ox_q + 1'b1;
      pos_q <= pos_q + 1'b1;
    end
  end

  // ---- address generation (combinational; wide temp + slice => width-clean) -
  wire signed [WA-1:0] oyW  = $signed({{EXT{1'b0}}, oy_q});
  wire signed [WA-1:0] oxW  = $signed({{EXT{1'b0}}, ox_q});
  wire signed [WA-1:0] HinW = $signed({{EXT{1'b0}}, Hin});
  wire signed [WA-1:0] WinW = $signed({{EXT{1'b0}}, Win});
  wire signed [WA-1:0] strW = $signed({{(WA-4){1'b0}}, stride});
  wire signed [WA-1:0] dilW = $signed({{(WA-4){1'b0}}, dil});
  wire signed [WA-1:0] khW  = $signed({{(WA-4){1'b0}}, kh});
  wire signed [WA-1:0] kwW  = $signed({{(WA-4){1'b0}}, kw});
  wire signed [WA-1:0] ptW  = $signed({{EXT{1'b0}}, pt[COORD_W-1:0]});  // pad >= 0
  wire signed [WA-1:0] plW  = $signed({{EXT{1'b0}}, pl[COORD_W-1:0]});

  wire signed [2*WA-1:0] iy_mul = oyW*strW + khW*dilW;   // oy*stride + kh*dil
  wire signed [2*WA-1:0] ix_mul = oxW*strW + kwW*dilW;

  wire signed [WA-1:0] iy = (mode == WF_UP2) ? (oyW >>> 1) : (iy_mul[WA-1:0] - ptW);
  wire signed [WA-1:0] ix = (mode == WF_UP2) ? (oxW >>> 1) : (ix_mul[WA-1:0] - plW);

  wire oob = (mode == WF_UP2) ? 1'b0
           : ((iy < 0) || (iy >= HinW) || (ix < 0) || (ix >= WinW));

  wire signed [2*WA-1:0] sp_off = iy*WinW + $signed({{WA{ix[WA-1]}}, ix});  // iy*Win + ix
  wire [IAW-1:0]         sp_addr = sp_off[IAW-1:0];

  // address presented to IBUF this (issuing) cycle; word returns RD_LAT later
  assign ib_addr = oob ? ic_plane_base : (ic_plane_base + sp_addr);

  // ---- read-latency alignment: pipeline the decision RD_LAT deep so each ----
  // emitted column pairs with its own ib_rdata. Stage 0 captures the issuing
  // cycle's decision; col_* read out of the last stage alongside ib_rdata.
  wire issue_vld  = busy_q;
  wire issue_last = busy_q & last_pos;

  logic                    vld_p  [0:RD_LAT-1];
  logic                    oob_p  [0:RD_LAT-1];
  logic                    last_p [0:RD_LAT-1];
  logic [POSW-1:0]         pos_p  [0:RD_LAT-1];
  logic signed [ACT_W-1:0] pad_p  [0:RD_LAT-1];
  integer st;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (st = 0; st < RD_LAT; st = st + 1) begin
        vld_p[st] <= 1'b0; oob_p[st] <= 1'b0; last_p[st] <= 1'b0;
        pos_p[st] <= '0;   pad_p[st] <= '0;
      end
    end else begin
      vld_p[0]  <= issue_vld;  oob_p[0] <= oob;  last_p[0] <= issue_last;
      pos_p[0]  <= pos_q;      pad_p[0] <= pad_value;
      for (st = 1; st < RD_LAT; st = st + 1) begin
        vld_p[st]  <= vld_p[st-1];  oob_p[st] <= oob_p[st-1];  last_p[st] <= last_p[st-1];
        pos_p[st]  <= pos_p[st-1];  pad_p[st] <= pad_p[st-1];
      end
    end
  end

  // busy spans issuing + the RD_LAT-deep read pipe still in flight
  logic   pipe_busy;
  integer sb;
  always @* begin
    pipe_busy = 1'b0;
    for (sb = 0; sb < RD_LAT; sb = sb + 1) pipe_busy = pipe_busy | vld_p[sb];
  end

  assign col_valid = vld_p [RD_LAT-1];
  assign col_pos   = pos_p [RD_LAT-1];
  assign col_last  = last_p[RD_LAT-1];
  assign col_vec   = oob_p[RD_LAT-1] ? {NLANES{pad_p[RD_LAT-1][ACT_W-1:0]}} : ib_rdata;
  assign busy      = busy_q | pipe_busy;
endmodule
