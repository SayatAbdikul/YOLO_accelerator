//============================================================================
// tb_ctrl_kick.sv — Phase-4 step 4.4b (parts ii+iii integrated): the whole
// control plane driven from the firmware bus, end to end.
//
//   PicoRV32(TB) ─bus─▶ csr ─go─▶ kick_fsm ─┬─load──▶ desc_loader ═io_link═▶ desc_ram
//                                            └─run───▶ seq_stub ──desc_idx──▶ desc_ram
//
// The TB acts as the decode/NMS firmware would: program DESC_BASE/DESC_COUNT,
// write CTRL.GO, then poll STATUS until DONE. Under the hood the kick FSM pulls
// the descriptor stream over the (stalling) GPIO link into desc_ram, then runs
// the sequencer (a light stand-in here) which walks the records to LAST_LAYER.
//
// PASS: (a) firmware sees DONE; (b) the loader moved exactly NREC*NW words;
// (c) every record in desc_ram is bit-exact vs golden; (d) the sequencer walked
// records 0..NREC-1 and stopped at LAST_LAYER, having consumed each record byte-
// for-byte (snooped in seq_stub.seen[]). The REAL seq composes with this exact
// control surface in argus_ctrl (lint-proven); the datapath run is step 4.5.
// Run from repo root.
//============================================================================
module tb_ctrl_kick import argus_pkg::*; ();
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
  localparam int BASE     = 16;               // non-zero base to exercise addr

  localparam [31:0] R_CTRL = 32'h00, R_STAT = 32'h04, R_BASE = 32'h08,
                    R_CNT  = 32'h0C, R_ZA   = 32'h10;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n;

  // ---- firmware bus ----
  logic        mem_valid;
  logic [31:0] mem_addr, mem_wdata;
  logic [3:0]  mem_wstrb;
  logic        mem_ready;
  logic [31:0] mem_rdata;

  // ---- control-plane nets ----
  logic                go, kick_busy, done_set;
  logic                ld_start, ld_done, ld_busy;
  logic                seq_start, seq_done, seq_busy;
  logic [EXT_AW-1:0]   desc_base;
  logic [IDXW-1:0]     desc_count;
  logic signed [ACT_W-1:0] za;
  logic [IDXW-1:0]     desc_idx;
  logic [REC_BITS-1:0] desc_rec;

  // ---- loader <-> io_link READ channel ----
  logic              rd_req_valid, rd_req_ready, rd_data_valid, rd_data_ready;
  logic [EXT_AW-1:0] rd_req_addr;
  logic [LEN_W-1:0]  rd_req_len;
  logic [DW-1:0]     rd_data;
  // ---- io_link <-> io_link_dev narrow link ----
  logic              o_valid, i_ready, i_valid, o_ready, link_busy;
  logic [FLIT_W-1:0] o_data, i_data;
  // ---- loader <-> desc_ram write ----
  logic              we;
  logic [WAW-1:0]    waddr;
  logic [DW-1:0]     wdata;

  // ======== DUTs ========
  csr #(.EXT_AW(EXT_AW), .IDXW(IDXW)) u_csr (
    .clk(clk), .rst_n(rst_n),
    .mem_valid(mem_valid), .mem_addr(mem_addr), .mem_wdata(mem_wdata),
    .mem_wstrb(mem_wstrb), .mem_ready(mem_ready), .mem_rdata(mem_rdata),
    .go(go), .desc_base(desc_base), .desc_count(desc_count), .za(za),
    .busy_in(kick_busy), .ld_busy(ld_busy), .seq_busy(seq_busy),
    .link_busy(link_busy), .done_set(done_set));

  kick_fsm u_kick (
    .clk(clk), .rst_n(rst_n), .go(go),
    .ld_start(ld_start), .ld_done(ld_done),
    .seq_start(seq_start), .seq_done(seq_done),
    .busy(kick_busy), .done_set(done_set));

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
    .ld_start(ld_start), .base(desc_base), .count(desc_count),
    .ld_busy(ld_busy), .ld_done(ld_done),
    .rd_req_valid(rd_req_valid), .rd_req_ready(rd_req_ready),
    .rd_req_addr(rd_req_addr), .rd_req_len(rd_req_len),
    .rd_data_valid(rd_data_valid), .rd_data_ready(rd_data_ready), .rd_data(rd_data),
    .we(we), .waddr(waddr), .wdata(wdata));

  desc_ram #(.DW(DW), .REC_BITS(REC_BITS), .NDESC(NDESC), .IDXW(IDXW)) u_dram (
    .clk(clk), .we(we), .waddr(waddr), .wdata(wdata),
    .raddr(desc_idx), .rrec(desc_rec));

  seq_stub #(.IDXW(IDXW), .REC_BITS(REC_BITS), .MAXREC(NDESC)) u_stub (
    .clk(clk), .rst_n(rst_n), .start(seq_start),
    .busy(seq_busy), .all_done(seq_done),
    .desc_idx(desc_idx), .desc_rec(desc_rec));

  // ======== golden records + accounting ========
  logic [REC_BITS-1:0] golden [0:NREC-1];
  integer words_written, errors, r, w, timeout;
  logic [31:0] rd;

  always @(posedge clk) if (rst_n && we) words_written = words_written + 1;

  task automatic mkrec(input integer i, output logic [REC_BITS-1:0] rec);
    begin
      rec = '0;
      rec[0   +: 4]  = (i % 5);
      rec[4   +: 12] = 12'(16 + i);
      rec[16  +: 12] = 12'(32 + i);
      rec[28  +: 12] = 12'(8  + i);
      rec[40  +: 12] = 12'(8  + i);
      rec[52  +: 12] = 12'(4  + i);
      rec[64  +: 12] = 12'(4  + i);
      rec[111 +: 8]  = (i == NREC-1) ? 8'h01 : 8'h00;  // LAST_LAYER on the last
      rec[119 +: 32] = 32'h0001_0000 + (i * 32'd256);
      rec[183 +: 32] = 32'h0008_0000 + (i * 32'd512);
      rec[215 +: 32] = 32'h0004_0000 + (i * 32'd64);
    end
  endtask

  task automatic bwrite(input [31:0] a, input [31:0] d);
    begin
      @(negedge clk);
      mem_addr = a; mem_wdata = d; mem_wstrb = 4'hF; mem_valid = 1;
      @(negedge clk);
      mem_valid = 0; mem_wstrb = 0; mem_addr = 0; mem_wdata = 0;
    end
  endtask

  task automatic bread(input [31:0] a, output [31:0] d);
    begin
      @(negedge clk);
      mem_addr = a; mem_wstrb = 0; mem_valid = 1;
      @(negedge clk);
      d = mem_rdata;
      mem_valid = 0; mem_addr = 0;
    end
  endtask

  initial begin
    errors = 0; words_written = 0;
    mem_valid = 0; mem_addr = 0; mem_wdata = 0; mem_wstrb = 0;

    for (r = 0; r < NREC; r = r + 1) begin
      mkrec(r, golden[r]);
      for (w = 0; w < NW; w = w + 1)
        u_dev.xmem[BASE + r*NW + w] = golden[r][w*DW +: DW];
    end

    rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1; @(negedge clk);

    // ---- firmware: program + kick ----
    bwrite(R_BASE, BASE);
    bwrite(R_CNT,  NREC);
    bwrite(R_ZA,   32'h0000_0000);
    bwrite(R_CTRL, 32'h0000_0001);            // GO

    // ---- firmware: poll STATUS until DONE ----
    timeout = 0;
    rd = 0;
    while (rd[1] !== 1'b1 && timeout < 4000) begin
      bread(R_STAT, rd);
      timeout = timeout + 1;
    end
    if (rd[1] !== 1'b1) begin errors=errors+1; $display("  never reached DONE (timeout)"); end

    // ---- (b) word-move accounting ----
    if (words_written != NREC*NW) begin
      errors = errors + 1;
      $display("  word-write count %0d != %0d", words_written, NREC*NW);
    end

    // ---- (c) desc_ram bit-exact vs golden ----
    for (r = 0; r < NREC; r = r + 1)
      if (u_dram.mem[r*NW+0] !== golden[r][0*DW +: DW] ||
          u_dram.mem[r*NW+1] !== golden[r][1*DW +: DW] ||
          u_dram.mem[r*NW+2] !== golden[r][2*DW +: DW]) begin
        errors = errors + 1;
        if (errors <= 8) $display("  desc_ram record %0d mismatch", r);
      end

    // ---- (d) the sequencer walked every record, in order, to LAST_LAYER ----
    if (u_stub.nseen != NREC) begin
      errors = errors + 1; $display("  seq walked %0d records != %0d", u_stub.nseen, NREC);
    end
    for (r = 0; r < NREC; r = r + 1)
      if (u_stub.seen[r] !== golden[r]) begin
        errors = errors + 1;
        if (errors <= 16) $display("  seq consumed record %0d != golden", r);
      end

    if (errors == 0)
      $display("TB tb_ctrl_kick: PASS (firmware GO -> %0d records loaded over io_link -> sequencer walked all to LAST_LAYER -> DONE)", NREC);
    else
      $display("TB tb_ctrl_kick: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
