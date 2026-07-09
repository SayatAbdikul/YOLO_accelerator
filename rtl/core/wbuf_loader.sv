//============================================================================
// wbuf_loader.sv — double-buffered weight-tile loader (doc 02 §2, §3.2).
//
// Phase-3 step 3d. The 16x16 array latches its full 2048-bit stationary weight
// tile in ONE cycle (mac_array.w_load + w_bus), but those weights now live in a
// narrow on-chip WBUF (sram_sp, DW=128b) that the DMA fills from off-chip — so a
// tile is NWORDS=16 WBUF words and reading it back is a 16-cycle (+RD_LAT)
// operation. Done naively that read would serialise BEFORE every pass, adding a
// 16+ cycle bubble on top of the unavoidable L=K+N-1 pipeline drain between
// weight-stationary passes.
//
// This loader hides the read with a SHADOW (front) buffer. While the array
// computes pass i out of its stationary per-PE w_reg (the back buffer), `prep`
// streams the NEXT tile's words out of WBUF into the shadow. At the pass
// boundary `swap` commits the shadow to the array in a single cycle through the
// EXISTING parallel w_load. shadow + the array's w_reg are the two buffers, so
// pe.sv / mac_array.sv / conv_engine.sv are UNTOUCHED — the double-buffering
// lives entirely here. The read overlaps P+L >> NWORDS cycles of compute, so the
// per-pass weight cost collapses to the one-cycle swap. (The L drain itself is
// inherent to a single weight-stationary array and is NOT what double-buffering
// removes; this hides the WBUF-read portion of the inter-pass bubble.)
//
// WBUF tile layout: because N*W_W = 128 = DW, each WBUF word is exactly one
// array reduction row — word w of a tile = the N output-channel weights of row
// k=w, little-endian by oc, i.e. word w == w_bus[w*DW +: DW]. The DMA lays tiles
// back-to-back (tile t at WBUF word t*NWORDS); the sequencer points src_base at
// the tile it wants prefetched.
//
// Read engine mirrors dma_fill/dma_drain: issue NWORDS sequential WBUF reads,
// capture each returned word into the shadow RD_LAT cycles later (registered-read
// SRAM). The shadow sink never stalls, so no skid FIFO is needed — a plain
// read-valid pipeline aligns capture to the registered data.
//============================================================================
module wbuf_loader
  import argus_pkg::*;
#(
  parameter int N      = ARRAY_N,            // array columns (output channels)
  parameter int K      = ARRAY_K,            // array rows (reduction terms)
  parameter int DW     = 128,                // WBUF word width
  parameter int WB_AW  = 10,                 // WBUF address width
  parameter int RD_LAT = 1                   // WBUF registered-read latency (>=1)
)(
  input  logic                clk,
  input  logic                rst_n,
  // ---- prep: read one tile (NWORDS words) from WBUF[src_base..] into shadow --
  input  logic                prep,          // pulse: begin filling the shadow
  input  logic [WB_AW-1:0]    src_base,      // WBUF word address of the tile's word 0
  output logic                prep_busy,     // high while streaming words into the shadow
  output logic                shadow_ready,  // high once the shadow holds a full tile
  // ---- swap: commit the shadow to the array (one-cycle parallel w_load) ------
  input  logic                swap,          // pulse: array <- shadow this cycle
  // ---- WBUF read port (synchronous; wb_rdata valid RD_LAT cycles after raddr) -
  output logic                wb_re,
  output logic [WB_AW-1:0]    wb_raddr,
  input  logic [DW-1:0]       wb_rdata,
  // ---- array weight interface (drives mac_array/conv_engine w_load + w_bus) ---
  output logic                w_load,
  output logic [N*K*W_W-1:0]  w_bus
);
  localparam int TILEBITS = N*K*W_W;            // 2048 for the committed config
  localparam int NWORDS   = TILEBITS / DW;      // 16 words per tile (N*W_W == DW)
  localparam int IW       = $clog2(NWORDS+1);   // counter width (counts 0..NWORDS)
  localparam int AIW      = $clog2(NWORDS);      // shadow array-index width (0..NWORDS-1)
  localparam [IW-1:0] NW   = NWORDS[IW-1:0];    // sized: words to issue/capture
  localparam [IW-1:0] NWm1 = NW - 1'b1;         // sized: last word index

  // shadow (front buffer): one WBUF word per array reduction row
  logic [DW-1:0]     shadow [0:NWORDS-1];
  logic              busy_q, ready_q;
  logic [WB_AW-1:0]  base_q;
  logic [IW-1:0]     ri;                          // read-issue index
  logic [IW-1:0]     wi;                          // capture (write-into-shadow) index
  logic [RD_LAT-1:0] rvld;                        // read-valid pipeline (RD_LAT deep)
  integer            sp;

  wire issue = busy_q & (ri < NW);                // issue a WBUF read this cycle
  wire cap   = rvld[RD_LAT-1];                    // wb_rdata valid for shadow word `wi`

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      busy_q <= 1'b0; ready_q <= 1'b0; base_q <= '0;
      ri <= '0; wi <= '0; rvld <= '0;
    end else begin
      // read-valid shift pipeline (empty loop body when RD_LAT==1)
      rvld[0] <= issue;
      for (sp = 1; sp < RD_LAT; sp = sp + 1) rvld[sp] <= rvld[sp-1];

      if (prep) begin
        busy_q <= 1'b1; ready_q <= 1'b0; base_q <= src_base; ri <= '0; wi <= '0;
      end else begin
        if (issue) ri <= ri + 1'b1;
        if (cap) begin
          shadow[wi[AIW-1:0]] <= wb_rdata;
          wi <= wi + 1'b1;
          if (wi == NWm1) begin busy_q <= 1'b0; ready_q <= 1'b1; end
        end
      end
    end
  end

  // assemble the 2048-bit w_bus from the shadow words (constant part-selects)
  genvar gw;
  generate
    for (gw = 0; gw < NWORDS; gw = gw + 1) begin : g_asm
      assign w_bus[gw*DW +: DW] = shadow[gw];
    end
  endgenerate

  wire [WB_AW-1:0] ri_ext = {{(WB_AW-IW){1'b0}}, ri};

  assign prep_busy    = busy_q;
  assign shadow_ready = ready_q;
  assign wb_re        = issue;
  assign wb_raddr     = base_q + ri_ext;
  assign w_load       = swap;                       // one-cycle parallel commit
endmodule
