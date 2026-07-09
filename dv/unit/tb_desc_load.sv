//============================================================================
// tb_desc_load.sv — Phase-4 step 4.4b (part ii): descriptor-stream load over
// the GPIO io_link into the on-chip desc_ram, bit-exact.
//
//   io_link_dev.xmem[base..] ─link(rd)─▶ io_link ─mem.port(rd)─▶ desc_loader
//                                                                     │
//                                                          word writes ▼
//                                                                  desc_ram
//
// We pack NREC distinct 384-bit descriptor records (3 words each, LSB word
// first) into the off-chip device, kick the loader, let the stalling link flush,
// then read every record back out of desc_ram (the SAME async record port `seq`
// uses) and compare to the golden records. A `descriptor` unpacker on the read
// port additionally confirms a couple of fields decode correctly. Run from repo
// root.
//============================================================================
module tb_desc_load import argus_pkg::*; ();
  localparam int DW       = ARRAY_N*ACT_W;   // 128
  localparam int EXT_AW   = 16;
  localparam int LEN_W    = 16;
  localparam int FLIT_W   = 16;
  localparam int REC_BITS = 384;
  localparam int IDXW     = 8;
  localparam int NDESC    = 8;
  localparam int NW       = REC_BITS / DW;    // 3
  localparam int WAW      = $clog2(NDESC*NW); // 5
  localparam int NREC     = 6;
  localparam int DEPTH    = 256;
  localparam int BASE     = 0;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n;

  // ---- loader <-> io_link generic READ channel ----
  logic              rd_req_valid, rd_req_ready, rd_data_valid, rd_data_ready;
  logic [EXT_AW-1:0] rd_req_addr;
  logic [LEN_W-1:0]  rd_req_len;
  logic [DW-1:0]     rd_data;

  // ---- io_link <-> io_link_dev narrow link ----
  logic              o_valid, i_ready, i_valid, o_ready;
  logic [FLIT_W-1:0] o_data, i_data;
  logic              link_busy;

  // ---- loader <-> desc_ram write port ----
  logic              we;
  logic [WAW-1:0]    waddr;
  logic [DW-1:0]     wdata;

  // ---- desc_ram read port (driven by TB) ----
  logic [IDXW-1:0]   raddr;
  logic [REC_BITS-1:0] rrec;

  // ---- loader command ----
  logic              ld_start, ld_busy, ld_done;
  logic [EXT_AW-1:0] ld_base;
  logic [IDXW-1:0]   ld_count;

  // ---- on-chip link master (READ only here; tie WRITE off) ----
  io_link #(.DW(DW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .FLIT_W(FLIT_W)) u_link (
    .clk(clk), .rst_n(rst_n), .busy(link_busy),
    .rd_req_valid(rd_req_valid), .rd_req_ready(rd_req_ready),
    .rd_req_addr(rd_req_addr), .rd_req_len(rd_req_len),
    .rd_data_valid(rd_data_valid), .rd_data_ready(rd_data_ready), .rd_data(rd_data),
    .wr_req_valid(1'b0), .wr_req_ready(), .wr_req_addr({EXT_AW{1'b0}}), .wr_req_len({LEN_W{1'b0}}),
    .wr_data_valid(1'b0), .wr_data_ready(), .wr_data({DW{1'b0}}),
    .o_valid(o_valid), .o_data(o_data), .i_ready(i_ready),
    .i_valid(i_valid), .i_data(i_data), .o_ready(o_ready));

  io_link_dev #(.DW(DW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .FLIT_W(FLIT_W), .DEPTH(DEPTH)) u_dev (
    .clk(clk), .rst_n(rst_n),
    .d_valid(o_valid), .d_data(o_data), .d_ready(i_ready),
    .u_valid(i_valid), .u_data(i_data), .u_ready(o_ready));

  desc_loader #(.DW(DW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .IDXW(IDXW),
                .REC_BITS(REC_BITS), .NDESC(NDESC)) u_ld (
    .clk(clk), .rst_n(rst_n),
    .ld_start(ld_start), .base(ld_base), .count(ld_count),
    .ld_busy(ld_busy), .ld_done(ld_done),
    .rd_req_valid(rd_req_valid), .rd_req_ready(rd_req_ready),
    .rd_req_addr(rd_req_addr), .rd_req_len(rd_req_len),
    .rd_data_valid(rd_data_valid), .rd_data_ready(rd_data_ready), .rd_data(rd_data),
    .we(we), .waddr(waddr), .wdata(wdata));

  desc_ram #(.DW(DW), .REC_BITS(REC_BITS), .NDESC(NDESC), .IDXW(IDXW)) u_dram (
    .clk(clk), .we(we), .waddr(waddr), .wdata(wdata),
    .raddr(raddr), .rrec(rrec));

  // ---- a descriptor unpacker on the read port (field-decode sanity) ----
  logic [3:0]  d_op;   logic [7:0] d_flags;   logic [31:0] d_in_addr, d_out_addr;
  logic [11:0] d_cin, d_cout, d_hin, d_win, d_hout, d_wout;
  logic [2:0]  d_k;    logic [1:0] d_str, d_pad, d_dil, d_als;
  logic [7:0]  d_th, d_tw, d_tc;
  logic [31:0] d_in2, d_wa, d_ba, d_ra;
  descriptor #(.REC_BITS(REC_BITS)) u_unpk (
    .rec(rrec), .op(d_op), .cin(d_cin), .cout(d_cout), .hin(d_hin), .win(d_win),
    .hout(d_hout), .wout(d_wout), .k(d_k), .stride(d_str), .pad(d_pad),
    .dilation(d_dil), .act_lut_sel(d_als), .tile_h(d_th), .tile_w(d_tw),
    .tile_c(d_tc), .flags(d_flags), .in_addr(d_in_addr), .in_addr2(d_in2),
    .w_addr(d_wa), .out_addr(d_out_addr), .bias_addr(d_ba), .req_addr(d_ra));

  // ---- golden records + word-write accounting ----
  logic [REC_BITS-1:0] golden [0:NREC-1];
  integer words_written, errors, r, w, k;

  always @(posedge clk) if (rst_n && we) words_written = words_written + 1;

  // build a distinct record per index (every field index-dependent)
  task automatic mkrec(input integer i, output logic [REC_BITS-1:0] rec);
    begin
      rec = '0;
      rec[0   +: 4]  = (i % 5);                       // op cycles CONV..ELTADD
      rec[4   +: 12] = 12'(16 + i);                   // cin
      rec[16  +: 12] = 12'(32 + i);                   // cout
      rec[28  +: 12] = 12'(8  + i);                   // hin
      rec[40  +: 12] = 12'(8  + i);                   // win
      rec[52  +: 12] = 12'(4  + i);                   // hout
      rec[64  +: 12] = 12'(4  + i);                   // wout
      rec[76  +: 3]  = 3'(1 + (i % 3));               // k
      rec[79  +: 2]  = 2'(i % 2);                     // stride
      rec[81  +: 2]  = 2'(i % 2);                     // pad
      rec[87  +: 8]  = 8'(i + 1);                     // tile_h
      rec[95  +: 8]  = 8'(i + 2);                     // tile_w
      rec[103 +: 8]  = 8'(i + 3);                     // tile_c
      rec[111 +: 8]  = (i == NREC-1) ? 8'h01 : 8'h00; // LAST_LAYER on the last
      rec[119 +: 32] = 32'h0001_0000 + (i * 32'd256); // in_addr
      rec[151 +: 32] = 32'h0002_0000 + (i * 32'd128); // in_addr2
      rec[183 +: 32] = 32'h0008_0000 + (i * 32'd512); // w_addr
      rec[215 +: 32] = 32'h0004_0000 + (i * 32'd64);  // out_addr
      rec[247 +: 32] = 32'h0003_0000 + (i * 32'd16);  // bias_addr
      rec[279 +: 32] = 32'h0005_0000 + (i * 32'd8);   // req_addr
    end
  endtask

  initial begin
    errors = 0; words_written = 0;
    ld_start = 0; ld_base = 0; ld_count = 0; raddr = 0;

    // build golden records and pack them into the off-chip device (LSB word first)
    for (r = 0; r < NREC; r = r + 1) begin
      mkrec(r, golden[r]);
      for (w = 0; w < NW; w = w + 1)
        u_dev.xmem[BASE + r*NW + w] = golden[r][w*DW +: DW];
    end

    rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1; @(negedge clk);

    // ---- kick the load ----
    ld_base = BASE[EXT_AW-1:0]; ld_count = NREC[IDXW-1:0];
    ld_start = 1; @(negedge clk); ld_start = 0;
    while (ld_busy)   @(negedge clk);
    while (link_busy) @(negedge clk);
    @(negedge clk);

    // ---- (a) word-write accounting ----
    if (words_written != NREC*NW) begin
      errors = errors + 1;
      $display("  word-write count %0d != %0d", words_written, NREC*NW);
    end

    // ---- (b) every record reads back bit-exact via the async record port ----
    for (r = 0; r < NREC; r = r + 1) begin
      raddr = r[IDXW-1:0];
      @(negedge clk);                       // let the async read settle
      if (rrec !== golden[r]) begin
        errors = errors + 1;
        if (errors <= 8) $display("  record %0d mismatch", r);
      end
      // (c) field-decode sanity via the descriptor unpacker
      if (d_op !== golden[r][3:0]) begin
        errors = errors + 1; $display("  record %0d op decode %0d != %0d", r, d_op, golden[r][3:0]);
      end
      if (d_in_addr !== golden[r][119 +: 32]) begin
        errors = errors + 1; $display("  record %0d in_addr decode mismatch", r);
      end
    end

    // ---- (d) LAST_LAYER flag lands only on the final record ----
    raddr = (NREC-1); @(negedge clk);
    if (d_flags[0] !== 1'b1) begin errors = errors + 1; $display("  last record LAST_LAYER not set"); end
    raddr = 0; @(negedge clk);
    if (d_flags[0] !== 1'b0) begin errors = errors + 1; $display("  record 0 LAST_LAYER wrongly set"); end

    if (errors == 0)
      $display("TB tb_desc_load: PASS (%0d records / %0d words streamed over a %0d-bit link into desc_ram, bit-exact + field-decoded)", NREC, NREC*NW, FLIT_W);
    else
      $display("TB tb_desc_load: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
