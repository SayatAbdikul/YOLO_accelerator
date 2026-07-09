//============================================================================
// tb_subgraph.sv — Phase-3 step-4d CAPSTONE: a small heterogeneous CNN subgraph
// run end-to-end through the integrated dataflow, with conv_engine AND sec_engine
// instantiated together and chained over mixed op types, layer by layer:
//
//   x0(16,8,8)
//    L1 conv 16->32 3x3 s1p1 +LReLU  -> c1(32,8,8)   [conv_engine, 2 oc_tiles]
//    L2 maxpool 2x2 s2 (c1)          -> p2(32,4,4)   [sec_engine POOL]
//    L3 conv 32->16 3x3 s1p1 +LReLU  -> c3(16,4,4)   [conv_engine]
//    L4 upsample2x (c3)              -> u4(16,8,8)   [sec_engine UP2]
//    L5 eltwise(u4, c1[0:16])        -> e5(16,8,8)   [sec_engine ELT: skip + slice]
//    L6 concat(e5, u4)               -> out(32,8,8)  [sec_engine CONCAT]
//
// Every layer reads its input from the PREVIOUS layer's external drain region
// (chained, like tb_chain_conv); the DAG edges — the L5 skip back to c1's region
// (sliced to its first 16 channels via the DMA source offset) and the reuse of
// u4 by both L5 and L6 — are just disjoint external regions re-read, no repack.
// One winform/IBUF/OBUF/DMA harness feeds both engines; a drain MUX selects which
// engine's result reaches out_stage per layer. Each layer's drain is checked
// bit-exact vs the numpy oracle (dv/export_vectors.py), so a failure localizes to
// one layer; the final region == the whole subgraph. The TB stands in for the
// Phase-4 descriptor sequencer. ZERO new RTL — composes 4a/4b (conv) + 4c (sec).
// Run from repo root.
//============================================================================
module tb_subgraph import argus_pkg::*; ();
  localparam int N    = 16;
  localparam int K    = 16;
  localparam int PMAX = 128;
  localparam int AW   = $clog2(PMAX);
  localparam int CW   = $clog2(PMAX+1);
  localparam int L    = K + N - 1;
  localparam int MAXOC= 64;
  localparam int MAXG = 64;              // max weight tiles (oc_tile × NPASS)
  localparam int MAXP = 128;
  // winform / IBUF geometry
  localparam int IAW    = 12;
  localparam int COORD_W= 12;
  localparam int MAXPOS = 256;
  localparam int RD_LAT = 1;
  localparam int POSW   = $clog2(MAXPOS);
  // DMA / memory-port geometry
  localparam int EXT_AW = 16;
  localparam int LEN_W  = 16;
  localparam int DWW    = N*ACT_W;       // 128-bit word
  localparam int WB_AW  = 11;
  localparam int OBAW   = 10;
  localparam int NWORDS = (N*K*W_W)/DWW; // words per weight tile (16)
  // iverilog 10.3 won't bind package params inside task scopes — alias them.
  localparam int ACTW  = ACT_W;
  localparam int BIASW = BIAS_W;
  localparam int MANTW = MANT_W;
  localparam int NWp   = N_W;

  // disjoint external-memory regions (xmem depth = 1<<IAW = 4096)
  localparam int IN0 = 0;     // x0 image          64 words
  localparam int WB1 = 64;    // L1 weight tiles   288  (n_oct2·NPASS9·16)
  localparam int WB3 = 352;   // L3 weight tiles   288  (n_oct1·NPASS18·16)
  localparam int R1  = 640;   // c1 (32,8,8)       128
  localparam int R2  = 768;   // p2 (32,4,4)       32
  localparam int R3  = 800;   // c3 (16,4,4)       16
  localparam int R4  = 816;   // u4 (16,8,8)       64
  localparam int R5  = 880;   // e5 (16,8,8)       64
  localparam int R6  = 944;   // out (32,8,8)      128

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  // ---- conv_engine control ----
  logic                pass_start, first_pass, en, w_load;
  logic [N*K*W_W-1:0]  w_bus;
  logic [N*BIAS_W-1:0] bias_bus;
  logic [N*MANT_W-1:0] mant_bus;
  logic [N*N_W-1:0]    n_bus;
  logic signed [31:0]  z_out;
  logic                lut_load;
  logic [7:0]          lut_addr;
  logic signed [7:0]   lut_data;
  logic                ce_drain_go, ce_drain_valid;
  logic [CW-1:0]       ce_n_pos;
  logic [AW-1:0]       ce_drain_pos;
  logic [N*ACT_W-1:0]  ce_y_codes;

  // ---- wbuf_loader control + WBUF read port ----
  logic                wl_prep, wl_swap, wl_busy, wl_ready;
  logic [WB_AW-1:0]    wl_src_base, wb_raddr;
  logic                wb_re;
  logic [DWW-1:0]      wb_rdata;

  // ---- sec_engine control ----
  logic [1:0]          se_op;
  logic                se_load, se_first, se_drain_go, se_drain_valid;
  logic [CW-1:0]       se_n_pos;
  logic [AW-1:0]       se_drain_pos;
  logic [N*ACT_W-1:0]  se_y_codes;
  logic signed [31:0]  cc_zin, cc_zout, cc_mant, cc_sh;
  logic signed [31:0]  ea_za, ea_zb, ea_zo, ea_am, ea_bm, ea_om, ea_ash, ea_bsh, ea_osh;

  // ---- winform control ----
  logic                wf_start, busy, mode;
  logic [3:0]          kh, kw, stride, dil;
  logic signed [COORD_W-1:0] pt, pl;
  logic [COORD_W-1:0]  Hin, Win, Hout, Wout;
  logic [IAW-1:0]      ic_plane_base, ib_addr;
  logic signed [ACT_W-1:0] pad_value;
  logic [N*ACT_W-1:0]  ib_rdata;
  logic                col_valid, col_last;
  logic [POSW-1:0]     col_pos;
  logic [N*ACT_W-1:0]  col_vec;

  // ---- DMA fill engine + memory port (read) ----
  logic                dma_start, dma_busy, dma_done, fill_wb;
  logic [EXT_AW-1:0]   dma_ext_base;
  logic [IAW-1:0]      dma_dst_base, dma_waddr;
  logic [LEN_W-1:0]    dma_len;
  logic                mp_req_valid, mp_req_ready, mp_data_valid, mp_data_ready;
  logic [EXT_AW-1:0]   mp_req_addr;
  logic [LEN_W-1:0]    mp_req_len;
  logic [N*ACT_W-1:0]  mp_data, dma_wdata;
  logic                dma_we;
  wire                 ib_we = dma_we & ~fill_wb;
  wire                 wb_we = dma_we &  fill_wb;

  // ---- result path: drain MUX -> out_stage -> OBUF -> dma_drain (write) ----
  logic                use_sec;             // 0 => conv_engine drains; 1 => sec_engine
  wire                 drv_valid = use_sec ? se_drain_valid : ce_drain_valid;
  wire [AW-1:0]        drv_pos   = use_sec ? se_drain_pos   : ce_drain_pos;
  wire [N*ACT_W-1:0]   drv_codes = use_sec ? se_y_codes     : ce_y_codes;
  logic [OBAW-1:0]     out_base;
  logic                ob_we, ob_re;
  logic [OBAW-1:0]     ob_waddr, ob_raddr;
  logic [N*ACT_W-1:0]  ob_wdata, ob_rdata;
  logic                dr_start, dr_busy, dr_done;
  logic [EXT_AW-1:0]   dr_ext_base;
  logic [OBAW-1:0]     dr_src_base;
  logic [LEN_W-1:0]    dr_len;
  logic                wmp_req_valid, wmp_req_ready, wmp_data_valid, wmp_data_ready;
  logic [EXT_AW-1:0]   wmp_req_addr;
  logic [LEN_W-1:0]    wmp_req_len;
  logic [N*ACT_W-1:0]  wmp_data;

  // ---- external memory (full-duplex) ----
  mem_pump_model #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .DEPTH(1<<IAW)) u_pump (
    .clk(clk), .rst_n(rst_n),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .wr_req_valid(wmp_req_valid), .wr_req_ready(wmp_req_ready),
    .wr_req_addr(wmp_req_addr), .wr_req_len(wmp_req_len),
    .wr_data_valid(wmp_data_valid), .wr_data_ready(wmp_data_ready), .wr_data(wmp_data));

  dma_fill #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .DST_AW(IAW), .LEN_W(LEN_W)) u_dma (
    .clk(clk), .rst_n(rst_n),
    .start(dma_start), .ext_base(dma_ext_base), .dst_base(dma_dst_base), .len(dma_len),
    .busy(dma_busy), .done(dma_done),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .dst_we(dma_we), .dst_waddr(dma_waddr), .dst_wdata(dma_wdata));

  sram_sp #(.DW(N*ACT_W), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(ib_we), .waddr(dma_waddr), .wdata(dma_wdata),
    .re(1'b1), .raddr(ib_addr), .rdata(ib_rdata));

  sram_sp #(.DW(DWW), .AW(WB_AW), .RD_LAT(RD_LAT)) u_wb (
    .clk(clk), .we(wb_we), .waddr(dma_waddr[WB_AW-1:0]), .wdata(dma_wdata),
    .re(wb_re), .raddr(wb_raddr), .rdata(wb_rdata));

  wbuf_loader #(.N(N), .K(K), .DW(DWW), .WB_AW(WB_AW), .RD_LAT(RD_LAT)) u_wl (
    .clk(clk), .rst_n(rst_n),
    .prep(wl_prep), .src_base(wl_src_base), .prep_busy(wl_busy), .shadow_ready(wl_ready),
    .swap(wl_swap), .wb_re(wb_re), .wb_raddr(wb_raddr), .wb_rdata(wb_rdata),
    .w_load(w_load), .w_bus(w_bus));

  winform #(.NLANES(N), .IAW(IAW), .COORD_W(COORD_W), .MAXPOS(MAXPOS), .RD_LAT(RD_LAT)) u_wf (
    .clk(clk), .rst_n(rst_n), .start(wf_start), .busy(busy),
    .mode(mode), .kh(kh), .kw(kw), .stride(stride), .dil(dil),
    .pt(pt), .pl(pl), .Hin(Hin), .Win(Win), .Hout(Hout), .Wout(Wout),
    .ic_plane_base(ic_plane_base), .pad_value(pad_value),
    .ib_addr(ib_addr), .ib_rdata(ib_rdata),
    .col_valid(col_valid), .col_pos(col_pos), .col_last(col_last), .col_vec(col_vec));

  conv_engine #(.N(N), .K(K), .PMAX(PMAX)) u_ce (
    .clk(clk), .rst_n(rst_n),
    .pass_start(pass_start), .first_pass(first_pass),
    .w_load(w_load), .w_bus(w_bus),
    .en(en), .in_valid(col_valid), .a_vec(col_vec),
    .bias_bus(bias_bus), .mant_bus(mant_bus), .n_bus(n_bus), .z_out(z_out),
    .lut_load(lut_load), .lut_addr(lut_addr), .lut_data(lut_data),
    .drain_go(ce_drain_go), .n_pos(ce_n_pos),
    .drain_valid(ce_drain_valid), .drain_pos(ce_drain_pos), .y_codes(ce_y_codes));

  sec_engine #(.N(N), .PMAX(PMAX), .POSW(POSW)) u_se (
    .clk(clk), .rst_n(rst_n),
    .op(se_op), .load_en(se_load), .first_pass(se_first),
    .col_valid(col_valid), .col_pos(col_pos), .col_vec(col_vec),
    .cc_zin(cc_zin), .cc_zout(cc_zout), .cc_mant(cc_mant), .cc_sh(cc_sh),
    .ea_za(ea_za), .ea_zb(ea_zb), .ea_zo(ea_zo),
    .ea_am(ea_am), .ea_bm(ea_bm), .ea_om(ea_om),
    .ea_ash(ea_ash), .ea_bsh(ea_bsh), .ea_osh(ea_osh),
    .drain_go(se_drain_go), .n_pos(se_n_pos),
    .drain_valid(se_drain_valid), .drain_pos(se_drain_pos), .y_codes(se_y_codes));

  out_stage #(.DW(N*ACT_W), .POS_W(AW), .OBUF_AW(OBAW)) u_os (
    .drain_valid(drv_valid), .drain_pos(drv_pos), .y_codes(drv_codes),
    .out_base(out_base),
    .obuf_we(ob_we), .obuf_waddr(ob_waddr), .obuf_wdata(ob_wdata));

  sram_sp #(.DW(N*ACT_W), .AW(OBAW), .RD_LAT(RD_LAT)) u_ob (
    .clk(clk), .we(ob_we), .waddr(ob_waddr), .wdata(ob_wdata),
    .re(ob_re), .raddr(ob_raddr), .rdata(ob_rdata));

  dma_drain #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .SRC_AW(OBAW), .LEN_W(LEN_W), .RD_LAT(RD_LAT)) u_dr (
    .clk(clk), .rst_n(rst_n),
    .start(dr_start), .ext_base(dr_ext_base), .src_base(dr_src_base), .len(dr_len),
    .busy(dr_busy), .done(dr_done),
    .src_re(ob_re), .src_raddr(ob_raddr), .src_rdata(ob_rdata),
    .wr_req_valid(wmp_req_valid), .wr_req_ready(wmp_req_ready),
    .wr_req_addr(wmp_req_addr), .wr_req_len(wmp_req_len),
    .wr_data_valid(wmp_data_valid), .wr_data_ready(wmp_data_ready), .wr_data(wmp_data));

  // ---- golden vectors ----
  logic [31:0] l1c[0:15], l3c[0:15];
  logic [31:0] l1w[0:MAXG*N*K-1], l3w[0:MAXG*N*K-1];
  logic [31:0] l1bias[0:MAXOC-1], l1mant[0:MAXOC-1], l1n[0:MAXOC-1], l1zout[0:0];
  logic [31:0] l3bias[0:MAXOC-1], l3mant[0:MAXOC-1], l3n[0:MAXOC-1], l3zout[0:0];
  logic [31:0] l2c[0:15], l4c[0:15], l5c[0:15], l6c[0:15], l5p[0:15], l6p[0:15];
  logic [31:0] cy[0:4095];                  // current layer expected, index c*P + p
  logic [31:0] lutv[0:255];

  // "current conv layer" staging (run_conv reads these)
  logic [31:0] cbias[0:MAXOC-1], cmant[0:MAXOC-1], cn[0:MAXOC-1];
  int cCout, cCin, cNPASS, cP, cHv, cWv, cnct, cnoct, cza, cczout;
  int cIB, cNG, cWB;

  int errors, oct, pass, p, k, j, cyc, tap, ict, g, ii, ng;
  int ib_writes, wb_writes, ob_writes, dr_beats, swaps;
  logic [DWW-1:0] wword, got_word, exp_word;

  always @(posedge clk) if (rst_n && ib_we)  ib_writes = ib_writes + 1;
  always @(posedge clk) if (rst_n && wb_we)  wb_writes = wb_writes + 1;
  always @(posedge clk) if (rst_n && ob_we)  ob_writes = ob_writes + 1;
  always @(posedge clk) if (rst_n && w_load) swaps     = swaps     + 1;
  always @(posedge clk) if (rst_n && wmp_data_valid && wmp_data_ready) dr_beats = dr_beats + 1;

  // ---- DMA fill: IBUF (to_wb=0) or WBUF (to_wb=1), dst_base..+nwords from ext ----
  task fill_buf(input int to_wb, input int ext_base, input int dst_base, input int nwords);
    begin
      fill_wb = to_wb[0];
      dma_ext_base = ext_base[EXT_AW-1:0]; dma_dst_base = dst_base[IAW-1:0];
      dma_len = nwords[LEN_W-1:0];
      dma_start=1; @(negedge clk); dma_start=0;
      while (dma_busy) @(negedge clk);
      @(negedge clk); fill_wb=0;
    end
  endtask

  // ---- DMA drain OBUF[0..nwords) to external[outx..] ----
  task drain_out(input int outx, input int nwords);
    begin
      dr_src_base='0; dr_ext_base=outx[EXT_AW-1:0]; dr_len=nwords[LEN_W-1:0];
      dr_start=1; @(negedge clk); dr_start=0;
      while (dr_busy) @(negedge clk);
      @(negedge clk);
    end
  endtask

  // ---- one winform sweep (geometry preset); both engines see the stream ----
  task wf_sweep;
    begin
      wf_start=1; @(negedge clk); wf_start=0;
      while (busy) @(negedge clk);
      @(negedge clk);
    end
  endtask

  // ---- check a drained [noct,Pv,16] region in ext-mem vs cy[c*Pv+p] ----
  task check_region(input int outx, input int noct, input int Pv, input string tag);
    begin
      for (oct=0; oct<noct; oct=oct+1)
        for (p=0; p<Pv; p=p+1) begin
          exp_word='0;
          for (j=0; j<N; j=j+1)
            exp_word[j*ACTW +: ACTW] = cy[(oct*16 + j)*Pv + p][ACTW-1:0];
          got_word = u_pump.xmem[outx + oct*Pv + p];
          if (got_word !== exp_word) begin
            errors=errors+1;
            if (errors<=12) $display("  %s oct=%0d p=%0d got=%h exp=%h", tag, oct, p, got_word, exp_word);
          end
        end
    end
  endtask

  // ---- stage a conv layer's counts/params/golden into the cur_* set ----
  task stage_conv(input int id);
    begin
      if (id==1) begin
        cCout=l1c[0]; cCin=l1c[1]; cNPASS=l1c[2]; cP=l1c[3];
        cHv=l1c[4]; cWv=l1c[5]; cnct=l1c[6]; cnoct=l1c[7]; cza=$signed(l1c[8]);
        cczout=$signed(l1zout[0]);
        for (ii=0; ii<MAXOC; ii=ii+1) begin cbias[ii]=l1bias[ii]; cmant[ii]=l1mant[ii]; cn[ii]=l1n[ii]; end
      end else begin
        cCout=l3c[0]; cCin=l3c[1]; cNPASS=l3c[2]; cP=l3c[3];
        cHv=l3c[4]; cWv=l3c[5]; cnct=l3c[6]; cnoct=l3c[7]; cza=$signed(l3c[8]);
        cczout=$signed(l3zout[0]);
        for (ii=0; ii<MAXOC; ii=ii+1) begin cbias[ii]=l3bias[ii]; cmant[ii]=l3mant[ii]; cn[ii]=l3n[ii]; end
      end
    end
  endtask

  // ---- run one conv layer end-to-end (conv_engine), ext->ext ----
  task run_conv(input int wsrc, input int isrc, input int outx);
    begin
      cIB = cnct*cHv*cWv; cNG = cnoct*cNPASS; cWB = cNG*NWORDS;
      use_sec=0; en=0;
      fill_buf(0, isrc, 0, cIB);                 // IBUF <- feature map
      fill_buf(1, wsrc, 0, cWB);                 // WBUF <- weight tiles
      z_out=cczout;
      Hout=((cHv + 2 - 2 - 1)/1 + 1); Wout=((cWv + 2 - 2 - 1)/1 + 1);   // 3x3 s1 p1 => Hout=Hin
      // prologue: load group 0
      wl_src_base='0; wl_prep=1; @(negedge clk); wl_prep=0;
      while (!wl_ready) @(negedge clk);
      wl_swap=1; @(negedge clk); wl_swap=0;
      for (oct=0; oct<cnoct; oct=oct+1) begin
        for (j=0; j<N; j=j+1) begin
          bias_bus[j*BIASW +: BIASW] = cbias[oct*16 + j];
          mant_bus[j*MANTW +: MANTW] = cmant[oct*16 + j];
          n_bus  [j*NWp   +: NWp]    = cn  [oct*16 + j][NWp-1:0];
        end
        for (pass=0; pass<cNPASS; pass=pass+1) begin
          g=oct*cNPASS + pass; tap=pass/cnct; ict=pass%cnct;
          pass_start=1; first_pass=(pass==0); @(negedge clk); pass_start=0;
          if (g+1 < cNG) begin wl_src_base=(g+1)*NWORDS; wl_prep=1; @(negedge clk); wl_prep=0; end
          mode=1'b0; kh=(tap/3); kw=(tap%3); stride=4'd1; dil=1;
          pt=12'd1; pl=12'd1; Hin=cHv[COORD_W-1:0]; Win=cWv[COORD_W-1:0];
          ic_plane_base=(ict*(cHv*cWv)); pad_value=cza[ACTW-1:0];
          en=1; wf_start=1; @(negedge clk); wf_start=0;
          while (busy) @(negedge clk);
          for (cyc=0; cyc<L+2; cyc=cyc+1) @(negedge clk);
          en=0;
          if (g+1 < cNG) begin while (!wl_ready) @(negedge clk); wl_swap=1; @(negedge clk); wl_swap=0; end
        end
        out_base=(oct*cP); ce_n_pos=cP[CW-1:0];
        ce_drain_go=1; @(negedge clk); ce_drain_go=0;
        for (cyc=0; cyc<cP+8; cyc=cyc+1) @(negedge clk);
      end
      drain_out(outx, cnoct*cP);
    end
  endtask

  // ---- POOL (sec_engine), 2x2 s2: isrc -> outx ----
  task run_pool(input int isrc, input int outx);
    begin
      use_sec=1; en=0; se_op=2'd0;
      cP=l2c[0]; cNPASS=l2c[1]; cnct=l2c[2]; cHv=l2c[3]; cWv=l2c[4];
      fill_buf(0, isrc, 0, cnct*cHv*cWv);
      for (oct=0; oct<cnct; oct=oct+1) begin
        for (pass=0; pass<cNPASS; pass=pass+1) begin
          tap=pass; mode=1'b0; kh=(tap/2); kw=(tap%2); stride=4'd2; dil=1; pt='0; pl='0;
          Hin=cHv[COORD_W-1:0]; Win=cWv[COORD_W-1:0];
          Hout=l2c[9][COORD_W-1:0]; Wout=l2c[10][COORD_W-1:0];
          ic_plane_base=(oct*(cHv*cWv)); pad_value=8'sh80;
          se_load=1; se_first=(pass==0); wf_sweep;
        end
        se_load=0; out_base=(oct*cP); se_n_pos=cP[CW-1:0];
        se_drain_go=1; @(negedge clk); se_drain_go=0;
        for (cyc=0; cyc<cP+8; cyc=cyc+1) @(negedge clk);
      end
      drain_out(outx, cnct*cP);
    end
  endtask

  // ---- UP2 (sec_engine): isrc -> outx ----
  task run_up2(input int isrc, input int outx);
    begin
      use_sec=1; en=0; se_op=2'd1; se_load=0;
      cP=l4c[0]; cnct=l4c[1]; cHv=l4c[2]; cWv=l4c[3];
      fill_buf(0, isrc, 0, cnct*cHv*cWv);
      for (oct=0; oct<cnct; oct=oct+1) begin
        mode=1'b1; kh='0; kw='0; stride=4'd1; dil=1; pt='0; pl='0;
        Hin=cHv[COORD_W-1:0]; Win=cWv[COORD_W-1:0];
        Hout=l4c[4][COORD_W-1:0]; Wout=l4c[5][COORD_W-1:0];
        ic_plane_base=(oct*(cHv*cWv)); pad_value='0; out_base=(oct*cP);
        wf_sweep;
      end
      drain_out(outx, cnct*cP);
    end
  endtask

  // ---- ELT (sec_engine): A=isrcA (load), B=isrcB (stream) -> outx ----
  task run_elt(input int isrcA, input int isrcB, input int outx);
    begin
      use_sec=1; en=0; se_op=2'd3;
      cP=l5c[0]; cnct=l5c[1]; cHv=l5c[2]; cWv=l5c[3];
      ea_za=$signed(l5p[0]); ea_zb=$signed(l5p[1]); ea_zo=$signed(l5p[2]);
      ea_am=$signed(l5p[3]); ea_bm=$signed(l5p[4]); ea_om=$signed(l5p[5]);
      ea_ash=$signed(l5p[6]); ea_bsh=$signed(l5p[7]); ea_osh=$signed(l5p[8]);
      fill_buf(0, isrcA, 0,            cnct*cHv*cWv);          // A -> IBUF[0..]
      fill_buf(0, isrcB, cnct*cHv*cWv, cnct*cHv*cWv);          // B -> IBUF[A..]
      for (oct=0; oct<cnct; oct=oct+1) begin
        mode=1'b0; kh='0; kw='0; stride=4'd1; dil=1; pt='0; pl='0;
        Hin=cHv[COORD_W-1:0]; Win=cWv[COORD_W-1:0]; Hout=cHv[COORD_W-1:0]; Wout=cWv[COORD_W-1:0];
        pad_value='0;
        se_load=1; se_first=0; ic_plane_base=(oct*(cHv*cWv)); wf_sweep;             // load A
        se_load=0; ic_plane_base=(cnct*cHv*cWv + oct*(cHv*cWv)); out_base=(oct*cP); // stream B + drain
        wf_sweep;
      end
      drain_out(outx, cnct*cP);
    end
  endtask

  // ---- CONCAT (sec_engine): inA -> ch[0:16], inB -> ch[16:32] -> outx ----
  task run_concat(input int isrcA, input int isrcB, input int outx);
    begin
      use_sec=1; en=0; se_op=2'd2; se_load=0;
      cP=l6c[0]; cnct=l6c[1]; cHv=l6c[2]; cWv=l6c[3];          // cnct = n_in (2)
      cc_zout=$signed(l6p[6]);
      fill_buf(0, isrcA, 0,        cHv*cWv);                   // A (16ch) -> IBUF[0..]
      fill_buf(0, isrcB, cHv*cWv,  cHv*cWv);                   // B (16ch) -> IBUF[H*W..]
      mode=1'b0; kh='0; kw='0; stride=4'd1; dil=1; pt='0; pl='0;
      Hin=cHv[COORD_W-1:0]; Win=cWv[COORD_W-1:0]; Hout=cHv[COORD_W-1:0]; Wout=cWv[COORD_W-1:0];
      pad_value='0;
      cc_zin=$signed(l6p[0]); cc_mant=$signed(l6p[1]); cc_sh=$signed(l6p[2]);
      ic_plane_base='0; out_base='0; wf_sweep;                 // A -> ch[0:16]
      cc_zin=$signed(l6p[3]); cc_mant=$signed(l6p[4]); cc_sh=$signed(l6p[5]);
      ic_plane_base=(cHv*cWv); out_base=cP[OBAW-1:0]; wf_sweep; // B -> ch[16:32]
      drain_out(outx, cnct*cP);
    end
  endtask

  initial begin
    errors=0; pass_start=0; first_pass=0; en=0; lut_load=0;
    ce_drain_go=0; bias_bus=0; mant_bus=0; n_bus=0; z_out=0; lut_addr=0; lut_data=0; ce_n_pos=0;
    wl_prep=0; wl_swap=0; wl_src_base=0;
    se_op=0; se_load=0; se_first=0; se_drain_go=0; se_n_pos=0;
    cc_zin=0; cc_zout=0; cc_mant=0; cc_sh=0;
    ea_za=0; ea_zb=0; ea_zo=0; ea_am=0; ea_bm=0; ea_om=0; ea_ash=0; ea_bsh=0; ea_osh=0;
    wf_start=0; mode=0; kh=0; kw=0; stride=1; dil=1; pt=0; pl=0;
    Hin=0; Win=0; Hout=0; Wout=0; ic_plane_base=0; pad_value=0;
    dma_start=0; dma_ext_base=0; dma_dst_base=0; dma_len=0; fill_wb=0;
    use_sec=0; out_base=0; dr_start=0; dr_ext_base=0; dr_src_base=0; dr_len=0;
    ib_writes=0; wb_writes=0; ob_writes=0; dr_beats=0; swaps=0;

    // golden vectors
    $readmemh("dv/unit/vectors/sg_l1_counts.hex", l1c);
    $readmemh("dv/unit/vectors/sg_l1_w.hex",     l1w);
    $readmemh("dv/unit/vectors/sg_l1_bias.hex",  l1bias);
    $readmemh("dv/unit/vectors/sg_l1_mant.hex",  l1mant);
    $readmemh("dv/unit/vectors/sg_l1_n.hex",     l1n);
    $readmemh("dv/unit/vectors/sg_l1_zout.hex",  l1zout);
    $readmemh("dv/unit/vectors/sg_l3_counts.hex", l3c);
    $readmemh("dv/unit/vectors/sg_l3_w.hex",     l3w);
    $readmemh("dv/unit/vectors/sg_l3_bias.hex",  l3bias);
    $readmemh("dv/unit/vectors/sg_l3_mant.hex",  l3mant);
    $readmemh("dv/unit/vectors/sg_l3_n.hex",     l3n);
    $readmemh("dv/unit/vectors/sg_l3_zout.hex",  l3zout);
    $readmemh("dv/unit/vectors/sg_l2_counts.hex", l2c);
    $readmemh("dv/unit/vectors/sg_l4_counts.hex", l4c);
    $readmemh("dv/unit/vectors/sg_l5_counts.hex", l5c);
    $readmemh("dv/unit/vectors/sg_l5_params.hex", l5p);
    $readmemh("dv/unit/vectors/sg_l6_counts.hex", l6c);
    $readmemh("dv/unit/vectors/sg_l6_params.hex", l6p);
    $readmemh("dv/unit/vectors/lut.hex",          lutv);

    // x0 image into ext memory at IN0
    $readmemh("dv/unit/vectors/sg_l1_ibuf.hex", u_pump.xmem, IN0);
    // pack L1 + L3 weight tiles into ext memory
    ng = l1c[7]*l1c[2];
    for (g=0; g<ng; g=g+1)
      for (k=0; k<K; k=k+1) begin
        wword='0; for (j=0;j<N;j=j+1) wword[j*W_W +: W_W] = l1w[(g*K+k)*N + j][W_W-1:0];
        u_pump.xmem[WB1 + g*NWORDS + k] = wword;
      end
    ng = l3c[7]*l3c[2];
    for (g=0; g<ng; g=g+1)
      for (k=0; k<K; k=k+1) begin
        wword='0; for (j=0;j<N;j=j+1) wword[j*W_W +: W_W] = l3w[(g*K+k)*N + j][W_W-1:0];
        u_pump.xmem[WB3 + g*NWORDS + k] = wword;
      end

    rst_n=0; @(negedge clk); @(negedge clk); rst_n=1; @(negedge clk);

    // broadcast the LeakyReLU LUT into conv_engine (shared by both convs)
    for (k=0; k<256; k=k+1) begin @(negedge clk); lut_load=1; lut_addr=k[7:0]; lut_data=$signed(lutv[k][7:0]); end
    @(negedge clk); lut_load=0;

    // ===== L1 conv 16->32 (x0 -> c1@R1) =====
    stage_conv(1); $readmemh("dv/unit/vectors/sg_l1_y.hex", cy);
    run_conv(WB1, IN0, R1);
    check_region(R1, l1c[7], l1c[3], "L1conv");
    // ===== L2 pool (c1 -> p2@R2) =====
    $readmemh("dv/unit/vectors/sg_l2_y.hex", cy);
    run_pool(R1, R2);
    check_region(R2, l2c[2], l2c[0], "L2pool");
    // ===== L3 conv 32->16 (p2 -> c3@R3) =====
    stage_conv(3); $readmemh("dv/unit/vectors/sg_l3_y.hex", cy);
    run_conv(WB3, R2, R3);
    check_region(R3, l3c[7], l3c[3], "L3conv");
    // ===== L4 up2 (c3 -> u4@R4) =====
    $readmemh("dv/unit/vectors/sg_l4_y.hex", cy);
    run_up2(R3, R4);
    check_region(R4, l4c[1], l4c[0], "L4up2");
    // ===== L5 eltwise(u4, c1[0:16]) (-> e5@R5) — skip from R1 + slice =====
    $readmemh("dv/unit/vectors/sg_l5_y.hex", cy);
    run_elt(R4, R1, R5);                        // A=u4@R4 ; B=c1[0:16] = first 64 words of R1
    check_region(R5, l5c[1], l5c[0], "L5elt");
    // ===== L6 concat(e5, u4) (-> out@R6) =====
    $readmemh("dv/unit/vectors/sg_l6_y.hex", cy);
    run_concat(R5, R4, R6);
    check_region(R6, l6c[1], l6c[0], "L6concat");

    if (errors==0)
      $display("TB tb_subgraph: PASS (6-layer subgraph conv->pool->conv->up2->eltwise(skip+slice)->concat, conv_engine+sec_engine chained ext->ext per layer, all bit-exact vs the oracle)");
    else
      $display("TB tb_subgraph: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
