//============================================================================
// tb_io_link.sv — Phase-4 step 4.4: full off-chip ROUND TRIP through the GPIO
// data-pump backend. The real dma_fill / dma_drain engines talk to io_link
// (the on-chip master) over the narrow FLIT_W-bit source-synchronous link;
// io_link_dev (the off-chip PSRAM model) sits at the far end with the backing
// xmem. NO behavioural mem_pump_model here — every external word now crosses
// the actual serialized pin bundle, NF=DW/FLIT_W flits at a time, with the
// device injecting 1-in-4 link stalls in both directions.
//
//   io_link_dev.xmem ─link(rd)─▶ io_link ─mem.port(rd)─▶ dma_fill ─▶ IBUF(sram_sp)
//   IBUF ─mem.port(wr)─▶ io_link ─link(wr)─▶ io_link_dev.xmem[OUT]
//
// PASS criteria (all bit-exact):
//   (a) FILL: every word DMA-written into IBUF == the source xmem pattern
//       (snooped at the buffer write port, independent of the read path);
//   (b) ROUND TRIP: dma_drain writes IBUF back over the link into xmem[OUT..],
//       and that region == the original pattern;
//   (c) link accounting: upstream data flits == M*NF, downstream data flits ==
//       M*NF, proving the words really were serialized (not a wide shortcut).
// Run from repo root.
//============================================================================
module tb_io_link import argus_pkg::*; ();
  localparam int N      = ARRAY_N;       // 16 lanes
  localparam int DW     = N*ACT_W;       // 128
  localparam int EXT_AW = 16;
  localparam int LEN_W  = 16;
  localparam int FLIT_W = 16;
  localparam int IAW    = 12;            // IBUF address width
  localparam int RD_LAT = 1;
  localparam int NF     = DW / FLIT_W;   // data flits per word (8)
  localparam int M      = 40;            // words to move (spans many bursts/flits)
  localparam int OUT    = 256;           // drain destination base in xmem
  localparam int DEPTH  = 1024;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n;

  // ---- generic memory port (chip side of io_link) ----
  logic              rd_req_valid, rd_req_ready, rd_data_valid, rd_data_ready;
  logic [EXT_AW-1:0] rd_req_addr;
  logic [LEN_W-1:0]  rd_req_len;
  logic [DW-1:0]     rd_data;
  logic              wr_req_valid, wr_req_ready, wr_data_valid, wr_data_ready;
  logic [EXT_AW-1:0] wr_req_addr;
  logic [LEN_W-1:0]  wr_req_len;
  logic [DW-1:0]     wr_data;

  // ---- narrow link ----
  logic              o_valid, i_ready, i_valid, o_ready;
  logic [FLIT_W-1:0] o_data, i_data;
  logic              link_busy;

  // ---- DMA control / buffer ports ----
  logic              fl_start, fl_busy, fl_done;
  logic [EXT_AW-1:0] fl_ext;
  logic [IAW-1:0]    fl_dst;
  logic [LEN_W-1:0]  fl_len;
  logic              fl_we;
  logic [IAW-1:0]    fl_waddr;
  logic [DW-1:0]     fl_wdata;

  logic              dr_start, dr_busy, dr_done;
  logic [EXT_AW-1:0] dr_ext;
  logic [IAW-1:0]    dr_src;
  logic [LEN_W-1:0]  dr_len;
  logic              ib_re;
  logic [IAW-1:0]    ib_raddr;
  logic [DW-1:0]     ib_rdata;

  // ---- on-chip master ----
  io_link #(.DW(DW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .FLIT_W(FLIT_W)) u_link (
    .clk(clk), .rst_n(rst_n), .busy(link_busy),
    .rd_req_valid(rd_req_valid), .rd_req_ready(rd_req_ready),
    .rd_req_addr(rd_req_addr), .rd_req_len(rd_req_len),
    .rd_data_valid(rd_data_valid), .rd_data_ready(rd_data_ready), .rd_data(rd_data),
    .wr_req_valid(wr_req_valid), .wr_req_ready(wr_req_ready),
    .wr_req_addr(wr_req_addr), .wr_req_len(wr_req_len),
    .wr_data_valid(wr_data_valid), .wr_data_ready(wr_data_ready), .wr_data(wr_data),
    .o_valid(o_valid), .o_data(o_data), .i_ready(i_ready),
    .i_valid(i_valid), .i_data(i_data), .o_ready(o_ready));

  // ---- off-chip device (holds xmem) ----
  io_link_dev #(.DW(DW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .FLIT_W(FLIT_W), .DEPTH(DEPTH)) u_dev (
    .clk(clk), .rst_n(rst_n),
    .d_valid(o_valid), .d_data(o_data), .d_ready(i_ready),
    .u_valid(i_valid), .u_data(i_data), .u_ready(o_ready));

  // ---- DMA fill: link READ channel -> IBUF write port ----
  dma_fill #(.DW(DW), .EXT_AW(EXT_AW), .DST_AW(IAW), .LEN_W(LEN_W)) u_fill (
    .clk(clk), .rst_n(rst_n),
    .start(fl_start), .ext_base(fl_ext), .dst_base(fl_dst), .len(fl_len),
    .busy(fl_busy), .done(fl_done),
    .rd_req_valid(rd_req_valid), .rd_req_ready(rd_req_ready),
    .rd_req_addr(rd_req_addr), .rd_req_len(rd_req_len),
    .rd_data_valid(rd_data_valid), .rd_data_ready(rd_data_ready), .rd_data(rd_data),
    .dst_we(fl_we), .dst_waddr(fl_waddr), .dst_wdata(fl_wdata));

  // ---- IBUF: synchronous-read SRAM (fill writes / drain reads) ----
  sram_sp #(.DW(DW), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(fl_we), .waddr(fl_waddr), .wdata(fl_wdata),
    .re(ib_re), .raddr(ib_raddr), .rdata(ib_rdata));

  // ---- DMA drain: IBUF read port -> link WRITE channel ----
  dma_drain #(.DW(DW), .EXT_AW(EXT_AW), .SRC_AW(IAW), .LEN_W(LEN_W), .RD_LAT(RD_LAT)) u_drain (
    .clk(clk), .rst_n(rst_n),
    .start(dr_start), .ext_base(dr_ext), .src_base(dr_src), .len(dr_len),
    .busy(dr_busy), .done(dr_done),
    .src_re(ib_re), .src_raddr(ib_raddr), .src_rdata(ib_rdata),
    .wr_req_valid(wr_req_valid), .wr_req_ready(wr_req_ready),
    .wr_req_addr(wr_req_addr), .wr_req_len(wr_req_len),
    .wr_data_valid(wr_data_valid), .wr_data_ready(wr_data_ready), .wr_data(wr_data));

  // ---- expected pattern + fill snoop ----
  logic [DW-1:0] expw [0:M-1];
  logic [DW-1:0] mirror [0:M-1];        // snooped IBUF writes
  int   fill_words, up_flits, dn_flits;
  int   errors, i, j;
  logic [7:0] b;

  // snoop the fill write port (independent of the read path)
  always @(posedge clk) if (rst_n && fl_we && fl_waddr < M[IAW-1:0]) begin
    mirror[fl_waddr] <= fl_wdata;
    fill_words = fill_words + 1;
  end
  // link data-flit accounting (control flits excluded by io_link state)
  always @(posedge clk) if (rst_n) begin
    if (i_valid & o_ready) up_flits = up_flits + 1;       // upstream (read data)
    if (o_valid & i_ready && (u_link.state == 3'd7))      // downstream L_WR data
      dn_flits = dn_flits + 1;
  end

  initial begin
    errors = 0; fill_words = 0; up_flits = 0; dn_flits = 0;
    fl_start = 0; fl_ext = 0; fl_dst = 0; fl_len = 0;
    dr_start = 0; dr_ext = 0; dr_src = 0; dr_len = 0;

    // build a deterministic pattern and load it into the off-chip device.
    for (i = 0; i < M; i = i + 1) begin
      for (j = 0; j < N; j = j + 1) begin
        b = (i*N + j) & 8'hFF;
        expw[i][j*ACT_W +: ACT_W] = b;
      end
      u_dev.xmem[i] = expw[i];
    end

    rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1; @(negedge clk);

    // ---- (a) FILL: xmem[0..M) --link--> IBUF[0..M) ----
    fl_ext = '0; fl_dst = '0; fl_len = M[LEN_W-1:0];
    fl_start = 1; @(negedge clk); fl_start = 0;
    while (fl_busy) @(negedge clk);
    while (link_busy) @(negedge clk);     // let the link flush
    @(negedge clk);

    if (fill_words != M) begin
      errors = errors + 1;
      $display("  FILL word-count %0d != %0d", fill_words, M);
    end
    for (i = 0; i < M; i = i + 1)
      if (mirror[i] !== expw[i]) begin
        errors = errors + 1;
        if (errors <= 8) $display("  FILL mismatch word %0d", i);
      end

    // ---- (b) ROUND TRIP: IBUF[0..M) --link--> xmem[OUT..OUT+M) ----
    dr_ext = OUT[EXT_AW-1:0]; dr_src = '0; dr_len = M[LEN_W-1:0];
    dr_start = 1; @(negedge clk); dr_start = 0;
    while (dr_busy) @(negedge clk);
    while (link_busy) @(negedge clk);     // last word still serializing onto link
    @(negedge clk);

    for (i = 0; i < M; i = i + 1)
      if (u_dev.xmem[OUT + i] !== expw[i]) begin
        errors = errors + 1;
        if (errors <= 16) $display("  DRAIN mismatch word %0d", i);
      end

    // ---- (c) link accounting: each leg serialized M*NF data flits ----
    if (up_flits != M*NF) begin
      errors = errors + 1;
      $display("  upstream data flits %0d != %0d", up_flits, M*NF);
    end
    if (dn_flits != M*NF) begin
      errors = errors + 1;
      $display("  downstream data flits %0d != %0d", dn_flits, M*NF);
    end

    if (errors == 0)
      $display("TB tb_io_link: PASS (%0d words round-tripped through a %0d-bit link, %0d flits/word, both legs stalled 1-in-4)", M, FLIT_W, NF);
    else
      $display("TB tb_io_link: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
