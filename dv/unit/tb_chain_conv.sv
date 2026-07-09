//============================================================================
// tb_chain_conv.sv — Phase-3 step-4b capstone: INTER-LAYER CHAINING. Two conv
// layers run back-to-back through the WHOLE integrated dataflow, where layer 2's
// input is layer 1's *hardware* output, re-fed through a second DMA round trip:
//
//   L1: ext(in)──▶DMA──▶IBUF─winform─▶conv(oc_tile loop)─drain─▶OBUF──▶DMA──▶ext(out1)
//   L2: ext(out1)─▶DMA──▶IBUF─winform─▶conv(oc_tile loop)─drain─▶OBUF──▶DMA──▶ext(out2)
//                  ▲ L1's drained tensor, read back verbatim as L2's feature map
//
// The drained [Cout/16, P, 16] channel-plane-major tensor is bit-identical in
// layout to an IBUF image, so L1's output region is a valid L2 input with NO
// repacking — that identity is the whole point of 4b. L1 == the il layer
// (Cin=32->Cout=64); L2 consumes it (Cin=64->Cout=32). The per-layer flow (DMA
// fill IBUF+WBUF, prologue, oc_tile loop with double-buffered weights, drain,
// DMA out) is factored into run_layer() and invoked twice. An intermediate check
// (L1 drain == il_y) isolates L1; the final check (L2 drain == cl2_y) confirms
// the chain == apply_lut(requant(conv2d(apply_lut(requant(conv2d(x)))))).
// ZERO new RTL — pure composition of steps 3a-3d/4a. Run from repo root.
//============================================================================
module tb_chain_conv import argus_pkg::*; ();
  localparam int N    = 16;
  localparam int K    = 16;
  localparam int PMAX = 128;
  localparam int AW   = $clog2(PMAX);
  localparam int CW   = $clog2(PMAX+1);
  localparam int L    = K + N - 1;
  localparam int MAXP = 128;
  localparam int MAXG = 128;             // max weight groups (oc_tile × NPASS)
  localparam int MAXOC= 128;             // max output channels
  // winform / IBUF geometry
  localparam int IAW    = 12;
  localparam int COORD_W= 12;
  localparam int MAXPOS = 256;
  localparam int RD_LAT = 1;
  localparam int POSW   = $clog2(MAXPOS);
  // DMA / memory-port geometry
  localparam int EXT_AW = 16;
  localparam int LEN_W  = 16;
  // WBUF + OBUF geometry
  localparam int DWW    = N*ACT_W;       // 128-bit word
  localparam int WB_AW  = 11;            // WBUF holds n_oct·NPASS·NWORDS words (1152)
  localparam int OBAW   = 10;            // OBUF holds n_oct·P words (<=256)
  localparam int NWORDS = (N*K*W_W)/DWW; // words per weight tile (16)
  // disjoint external-memory regions (xmem depth = 1<<IAW = 4096)
  localparam int IN1_EXT_BASE  = 0;      // L1 feature map        [0,    128)
  localparam int WB1_EXT_BASE  = 512;    // L1 weight tiles       [512,  1664)
  localparam int OUT1_EXT_BASE = 2048;   // L1 output = L2 input  [2048, 2304)
  localparam int WB2_EXT_BASE  = 2304;   // L2 weight tiles       [2304, 3456)
  localparam int OUT2_EXT_BASE = 3456;   // L2 output             [3456, 3584)
  // iverilog 10.3 won't bind module-level `import argus_pkg::*` symbols inside
  // task scopes (module localparams below DO bind there); alias the package
  // widths used in run_layer/check_layer so their part-selects resolve.
  localparam int ACTW  = ACT_W;
  localparam int BIASW = BIAS_W;
  localparam int MANTW = MANT_W;
  localparam int NWp   = N_W;

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  // ---- conv_engine control (weights from the WBUF loader) ----
  logic                pass_start, first_pass, en;
  logic                w_load;
  logic [N*K*W_W-1:0]  w_bus;
  logic [N*BIAS_W-1:0] bias_bus;
  logic [N*MANT_W-1:0] mant_bus;
  logic [N*N_W-1:0]    n_bus;
  logic signed [31:0]  z_out;
  logic                lut_load;
  logic [7:0]          lut_addr;
  logic signed [7:0]   lut_data;
  logic                drain_go, drain_valid;
  logic [CW-1:0]       n_pos;
  logic [AW-1:0]       drain_pos;
  logic [N*ACT_W-1:0]  y_codes;

  // ---- wbuf_loader control + WBUF read port ----
  logic                wl_prep, wl_swap, wl_busy, wl_ready;
  logic [WB_AW-1:0]    wl_src_base;
  logic                wb_re;
  logic [WB_AW-1:0]    wb_raddr;
  logic [DWW-1:0]      wb_rdata;

  // ---- winform control ----
  logic                wf_start, busy, mode;
  logic [3:0]          kh, kw, stride, dil;
  logic signed [COORD_W-1:0] pt, pl;
  logic [COORD_W-1:0]  Hin, Win, Hout, Wout;
  logic [IAW-1:0]      ic_plane_base;
  logic signed [ACT_W-1:0] pad_value;
  logic [IAW-1:0]      ib_addr;
  logic [N*ACT_W-1:0]  ib_rdata;
  logic                col_valid, col_last;
  logic [POSW-1:0]     col_pos;
  logic [N*ACT_W-1:0]  col_vec;

  // ---- shared DMA fill engine + generic memory port (read) ----
  logic                dma_start, dma_busy, dma_done;
  logic [EXT_AW-1:0]   dma_ext_base;
  logic [IAW-1:0]      dma_dst_base;
  logic [LEN_W-1:0]    dma_len;
  logic                mp_req_valid, mp_req_ready, mp_data_valid, mp_data_ready;
  logic [EXT_AW-1:0]   mp_req_addr;
  logic [LEN_W-1:0]    mp_req_len;
  logic [N*ACT_W-1:0]  mp_data;
  logic                dma_we;
  logic [IAW-1:0]      dma_waddr;
  logic [N*ACT_W-1:0]  dma_wdata;
  // destination demux: one fill engine -> IBUF or WBUF
  logic                fill_wb;
  wire                 ib_we = dma_we & ~fill_wb;
  wire                 wb_we = dma_we &  fill_wb;

  // ---- result path: out_stage -> OBUF -> dma_drain -> memory port (write) ----
  logic [OBAW-1:0]     out_base;
  logic                ob_we;
  logic [OBAW-1:0]     ob_waddr;
  logic [N*ACT_W-1:0]  ob_wdata;
  logic                ob_re;
  logic [OBAW-1:0]     ob_raddr;
  logic [N*ACT_W-1:0]  ob_rdata;
  logic                dr_start, dr_busy, dr_done;
  logic [EXT_AW-1:0]   dr_ext_base;
  logic [OBAW-1:0]     dr_src_base;
  logic [LEN_W-1:0]    dr_len;
  logic                wmp_req_valid, wmp_req_ready, wmp_data_valid, wmp_data_ready;
  logic [EXT_AW-1:0]   wmp_req_addr;
  logic [LEN_W-1:0]    wmp_req_len;
  logic [N*ACT_W-1:0]  wmp_data;

  // winform feeds the array
  wire [K*ACT_W-1:0] a_vec    = col_vec;
  wire               in_valid = col_valid;

  // ---- external memory (full-duplex: feature map + weights in, result out) ----
  mem_pump_model #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .DEPTH(1<<IAW)) u_pump (
    .clk(clk), .rst_n(rst_n),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .wr_req_valid(wmp_req_valid), .wr_req_ready(wmp_req_ready),
    .wr_req_addr(wmp_req_addr), .wr_req_len(wmp_req_len),
    .wr_data_valid(wmp_data_valid), .wr_data_ready(wmp_data_ready), .wr_data(wmp_data));

  // ---- shared DMA fill engine ----
  dma_fill #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .DST_AW(IAW), .LEN_W(LEN_W)) u_dma (
    .clk(clk), .rst_n(rst_n),
    .start(dma_start), .ext_base(dma_ext_base), .dst_base(dma_dst_base), .len(dma_len),
    .busy(dma_busy), .done(dma_done),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .dst_we(dma_we), .dst_waddr(dma_waddr), .dst_wdata(dma_wdata));

  // ---- IBUF (feature map) ----
  sram_sp #(.DW(N*ACT_W), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(ib_we), .waddr(dma_waddr), .wdata(dma_wdata),
    .re(1'b1), .raddr(ib_addr), .rdata(ib_rdata));

  // ---- WBUF (all oc_tiles' weight tiles) ----
  sram_sp #(.DW(DWW), .AW(WB_AW), .RD_LAT(RD_LAT)) u_wb (
    .clk(clk), .we(wb_we), .waddr(dma_waddr[WB_AW-1:0]), .wdata(dma_wdata),
    .re(wb_re), .raddr(wb_raddr), .rdata(wb_rdata));

  // ---- WBUF double-buffered loader ----
  wbuf_loader #(.N(N), .K(K), .DW(DWW), .WB_AW(WB_AW), .RD_LAT(RD_LAT)) u_wl (
    .clk(clk), .rst_n(rst_n),
    .prep(wl_prep), .src_base(wl_src_base), .prep_busy(wl_busy), .shadow_ready(wl_ready),
    .swap(wl_swap),
    .wb_re(wb_re), .wb_raddr(wb_raddr), .wb_rdata(wb_rdata),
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
    .en(en), .in_valid(in_valid), .a_vec(a_vec),
    .bias_bus(bias_bus), .mant_bus(mant_bus), .n_bus(n_bus), .z_out(z_out),
    .lut_load(lut_load), .lut_addr(lut_addr), .lut_data(lut_data),
    .drain_go(drain_go), .n_pos(n_pos),
    .drain_valid(drain_valid), .drain_pos(drain_pos), .y_codes(y_codes));

  out_stage #(.DW(N*ACT_W), .POS_W(AW), .OBUF_AW(OBAW)) u_os (
    .drain_valid(drain_valid), .drain_pos(drain_pos), .y_codes(y_codes),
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

  // ---- golden vectors: L1 (il_*) and L2 (cl2_*) ----
  logic [31:0] ilc  [0:31];
  logic [31:0] ilw  [0:MAXG*N*K-1];
  logic [31:0] ily  [0:MAXOC*MAXP-1];
  logic [31:0] ilbias [0:MAXOC-1], ilmant [0:MAXOC-1], iln [0:MAXOC-1], ilzout [0:0];
  logic [31:0] c2c  [0:31];
  logic [31:0] c2w  [0:MAXG*N*K-1];
  logic [31:0] c2y  [0:MAXOC*MAXP-1];
  logic [31:0] c2bias [0:MAXOC-1], c2mant [0:MAXOC-1], c2n [0:MAXOC-1], c2zout [0:0];
  logic [31:0] lutv [0:255];

  // ---- "current layer" staging (run_layer reads these; set by stage_layer) ----
  logic [31:0] cbias [0:MAXOC-1], cmant [0:MAXOC-1], cn [0:MAXOC-1];
  logic [31:0] cy    [0:MAXOC*MAXP-1];
  int cCout, cCin, cNPASS, cP, cHv, cWv, cKH, cKW, cstr, cpad, cza, cnct, cnoct, cczout;
  int cIB, cNG, cWB;

  int ng1, ng2;
  int errors, oct, pass, p, k, j, cyc, tap, ict, g, ii;
  int ib_writes, wb_writes, ob_writes, dr_beats, swaps, stalls;
  logic [DWW-1:0] wword, got_word, exp_word;

  // self-check counters (zeroed per-layer at the top of run_layer)
  always @(posedge clk) if (rst_n && ib_we)  ib_writes = ib_writes + 1;
  always @(posedge clk) if (rst_n && wb_we)  wb_writes = wb_writes + 1;
  always @(posedge clk) if (rst_n && ob_we)  ob_writes = ob_writes + 1;
  always @(posedge clk) if (rst_n && w_load) swaps     = swaps     + 1;
  always @(posedge clk) if (rst_n && wmp_data_valid && wmp_data_ready) dr_beats = dr_beats + 1;

  // ---- stage one layer's counts + requant params + golden into the cur_* set --
  task stage_layer(input int id);
    begin
      if (id == 1) begin
        cCout=ilc[0]; cCin=ilc[1]; cNPASS=ilc[2]; cP=ilc[3];
        cHv=ilc[4]; cWv=ilc[5]; cKH=ilc[6]; cKW=ilc[7];
        cstr=ilc[8]; cpad=ilc[9]; cza=$signed(ilc[10]); cnct=ilc[11]; cnoct=ilc[12];
        cczout=$signed(ilzout[0]);
        for (ii=0; ii<MAXOC; ii=ii+1) begin
          cbias[ii]=ilbias[ii]; cmant[ii]=ilmant[ii]; cn[ii]=iln[ii];
        end
        for (ii=0; ii<MAXOC*MAXP; ii=ii+1) cy[ii]=ily[ii];
      end else begin
        cCout=c2c[0]; cCin=c2c[1]; cNPASS=c2c[2]; cP=c2c[3];
        cHv=c2c[4]; cWv=c2c[5]; cKH=c2c[6]; cKW=c2c[7];
        cstr=c2c[8]; cpad=c2c[9]; cza=$signed(c2c[10]); cnct=c2c[11]; cnoct=c2c[12];
        cczout=$signed(c2zout[0]);
        for (ii=0; ii<MAXOC; ii=ii+1) begin
          cbias[ii]=c2bias[ii]; cmant[ii]=c2mant[ii]; cn[ii]=c2n[ii];
        end
        for (ii=0; ii<MAXOC*MAXP; ii=ii+1) cy[ii]=c2y[ii];
      end
    end
  endtask

  // ---- run the full integrated dataflow for ONE layer, ext->ext ----
  //   wsrc : ext-mem base of this layer's packed weight tiles
  //   isrc : ext-mem base of this layer's feature map (= prev layer's drain!)
  //   outx : ext-mem base to drain this layer's output to
  task run_layer(input int wsrc, input int isrc, input int outx);
    begin
      cIB = cnct*cHv*cWv;          // IBUF words = nct · Hin · Win
      cNG = cnoct*cNPASS;          // total weight tiles
      cWB = cNG*NWORDS;            // WBUF words

      @(negedge clk);
      ib_writes=0; wb_writes=0; ob_writes=0; dr_beats=0; swaps=0; stalls=0;

      // ---- DMA-fill the feature map into IBUF ----
      fill_wb=0;
      dma_ext_base=isrc; dma_dst_base='0; dma_len=cIB[LEN_W-1:0];
      dma_start=1; @(negedge clk); dma_start=0;
      while (dma_busy) @(negedge clk);
      @(negedge clk);
      if (ib_writes != cIB) begin
        errors=errors+1; $display("  IBUF fill wrote %0d, expected %0d", ib_writes, cIB);
      end

      // ---- DMA-fill ALL weight tiles into WBUF (same engine, demuxed dest) ----
      fill_wb=1;
      dma_ext_base=wsrc; dma_dst_base='0; dma_len=cWB[LEN_W-1:0];
      dma_start=1; @(negedge clk); dma_start=0;
      while (dma_busy) @(negedge clk);
      @(negedge clk);
      fill_wb=0;
      if (wb_writes != cWB) begin
        errors=errors+1; $display("  WBUF fill wrote %0d, expected %0d", wb_writes, cWB);
      end

      z_out=cczout;
      Hout=( (cHv + 2*cpad - (cKH-1) - 1)/cstr + 1 );
      Wout=( (cWv + 2*cpad - (cKW-1) - 1)/cstr + 1 );

      // ---- PROLOGUE: load group 0 (oc_tile 0, pass 0) into the array ----
      wl_src_base='0;
      wl_prep=1; @(negedge clk); wl_prep=0;
      while (!wl_ready) @(negedge clk);
      wl_swap=1; @(negedge clk); wl_swap=0;

      // ---- oc_tile OUTER loop (one physical array, time-multiplexed) ----
      for (oct=0; oct<cnoct; oct=oct+1) begin
        for (j=0; j<N; j=j+1) begin
          bias_bus[j*BIASW +: BIASW] = cbias[oct*16 + j];
          mant_bus[j*MANTW +: MANTW] = cmant[oct*16 + j];
          n_bus  [j*NWp   +: NWp]    = cn  [oct*16 + j][NWp-1:0];
        end

        for (pass=0; pass<cNPASS; pass=pass+1) begin
          g   = oct*cNPASS + pass;
          tap = pass / cnct;
          ict = pass % cnct;

          pass_start=1; first_pass=(pass==0); @(negedge clk); pass_start=0;

          // PREFETCH the next group's tile (overlaps the compute below)
          if (g+1 < cNG) begin
            wl_src_base = (g+1)*NWORDS;
            wl_prep=1; @(negedge clk); wl_prep=0;
          end

          // stream this pass (winform forms windows from the DMA-filled IBUF)
          mode=1'b0; kh=(tap/cKW); kw=(tap%cKW);
          stride=cstr[3:0]; dil=1;
          pt=cpad[COORD_W-1:0]; pl=cpad[COORD_W-1:0];
          Hin=cHv[COORD_W-1:0]; Win=cWv[COORD_W-1:0];
          ic_plane_base=(ict*(cHv*cWv)); pad_value=cza[ACTW-1:0];

          en=1; wf_start=1; @(negedge clk); wf_start=0;
          while (busy) @(negedge clk);
          for (cyc=0; cyc<L+2; cyc=cyc+1) @(negedge clk);
          en=0;

          // SWAP the prefetched group into the array (0 stalls => fully hidden)
          if (g+1 < cNG) begin
            if (!wl_ready) stalls=stalls+1;
            while (!wl_ready) @(negedge clk);
            wl_swap=1; @(negedge clk); wl_swap=0;
          end
        end

        // ---- drain this oc_tile's 16 channels to OBUF at base oct·P ----
        out_base = (oct*cP);
        n_pos = cP[CW-1:0];
        drain_go=1; @(negedge clk); drain_go=0;
        for (cyc=0; cyc<cP+8; cyc=cyc+1) @(negedge clk);
        if (ob_writes != (oct+1)*cP) begin
          errors=errors+1;
          $display("  OBUF after oc_tile %0d: %0d words, expected %0d", oct, ob_writes, (oct+1)*cP);
        end
      end

      // ---- DMA-drain the WHOLE OBUF [0, n_oct·P) out to external memory ----
      dr_src_base='0;
      dr_ext_base=outx;
      dr_len=(cnoct*cP);
      dr_start=1; @(negedge clk); dr_start=0;
      while (dr_busy) @(negedge clk);
      @(negedge clk);
      if (dr_beats != cnoct*cP) begin
        errors=errors+1; $display("  drain wrote %0d, expected %0d", dr_beats, cnoct*cP);
      end
      if (swaps != cNG) begin
        errors=errors+1; $display("  swap-count mismatch: %0d != %0d", swaps, cNG);
      end
      if (stalls != 0) begin
        errors=errors+1; $display("  double-buffer not hidden: %0d/%0d swaps stalled", stalls, cNG-1);
      end
    end
  endtask

  // ---- check a drained layer output (in ext-mem at outx) vs the staged golden -
  task check_layer(input int outx, input string tag);
    begin
      for (oct=0; oct<cnoct; oct=oct+1)
        for (p=0; p<cP; p=p+1) begin
          exp_word='0;
          for (j=0; j<N; j=j+1)
            exp_word[j*ACTW +: ACTW] = cy[(oct*16 + j)*cP + p][ACTW-1:0];
          got_word = u_pump.xmem[outx + oct*cP + p];
          if (got_word !== exp_word) begin
            errors=errors+1;
            if (errors<=8) $display("  %s oct=%0d p=%0d got=%h exp=%h", tag, oct, p, got_word, exp_word);
          end
        end
    end
  endtask

  initial begin
    errors=0; pass_start=0; first_pass=0; en=0;
    lut_load=0; drain_go=0; bias_bus=0; mant_bus=0; n_bus=0; z_out=0;
    lut_addr=0; lut_data=0; n_pos=0;
    wf_start=0; mode=0; kh=0; kw=0; stride=1; dil=1; pt=0; pl=0;
    Hin=0; Win=0; Hout=0; Wout=0; ic_plane_base=0; pad_value=0;
    dma_start=0; dma_ext_base=0; dma_dst_base=0; dma_len=0; fill_wb=0;
    wl_prep=0; wl_swap=0; wl_src_base=0;
    out_base=0; dr_start=0; dr_ext_base=0; dr_src_base=0; dr_len=0;
    ib_writes=0; wb_writes=0; ob_writes=0; dr_beats=0; swaps=0; stalls=0;

    // ---- L1 golden (the il layer) ----
    $readmemh("dv/unit/vectors/il_counts.hex", ilc);
    $readmemh("dv/unit/vectors/il_w.hex",    ilw);
    $readmemh("dv/unit/vectors/il_y.hex",    ily);
    $readmemh("dv/unit/vectors/il_bias.hex", ilbias);
    $readmemh("dv/unit/vectors/il_mant.hex", ilmant);
    $readmemh("dv/unit/vectors/il_n.hex",    iln);
    $readmemh("dv/unit/vectors/il_zout.hex", ilzout);
    // ---- L2 golden (the chain second conv) ----
    $readmemh("dv/unit/vectors/cl2_counts.hex", c2c);
    $readmemh("dv/unit/vectors/cl2_w.hex",    c2w);
    $readmemh("dv/unit/vectors/cl2_y.hex",    c2y);
    $readmemh("dv/unit/vectors/cl2_bias.hex", c2bias);
    $readmemh("dv/unit/vectors/cl2_mant.hex", c2mant);
    $readmemh("dv/unit/vectors/cl2_n.hex",    c2n);
    $readmemh("dv/unit/vectors/cl2_zout.hex", c2zout);
    $readmemh("dv/unit/vectors/lut.hex",      lutv);

    // L1 feature map into external memory at IN1_EXT_BASE
    $readmemh("dv/unit/vectors/il_ibuf.hex", u_pump.xmem);

    ng1 = ilc[12]*ilc[2];          // L1 total weight tiles (n_oct·NPASS)
    ng2 = c2c[12]*c2c[2];          // L2 total weight tiles

    // pack L1 weight tiles into ext-mem at [WB1_EXT_BASE, +ng1·NWORDS)
    for (g = 0; g < ng1; g = g + 1)
      for (k = 0; k < K; k = k + 1) begin
        wword = '0;
        for (j = 0; j < N; j = j + 1)
          wword[j*W_W +: W_W] = ilw[(g*K + k)*N + j][W_W-1:0];
        u_pump.xmem[WB1_EXT_BASE + g*NWORDS + k] = wword;
      end
    // pack L2 weight tiles into ext-mem at [WB2_EXT_BASE, +ng2·NWORDS)
    for (g = 0; g < ng2; g = g + 1)
      for (k = 0; k < K; k = k + 1) begin
        wword = '0;
        for (j = 0; j < N; j = j + 1)
          wword[j*W_W +: W_W] = c2w[(g*K + k)*N + j][W_W-1:0];
        u_pump.xmem[WB2_EXT_BASE + g*NWORDS + k] = wword;
      end

    rst_n=0; @(negedge clk); @(negedge clk); rst_n=1;

    // broadcast-load the activation LUT into every lane (shared by both layers)
    for (k=0; k<256; k=k+1) begin
      @(negedge clk); lut_load=1; lut_addr=k[7:0]; lut_data=$signed(lutv[k][7:0]);
    end
    @(negedge clk); lut_load=0;

    // ================= LAYER 1 (ext in -> ext out1) =================
    stage_layer(1);
    run_layer(WB1_EXT_BASE, IN1_EXT_BASE, OUT1_EXT_BASE);
    // intermediate: L1's drained output must equal il_y (isolates L1)
    check_layer(OUT1_EXT_BASE, "L1");

    // ============ LAYER 2 (L1 HW output @out1 -> ext out2) ============
    // the round trip: L2's feature map is read straight from L1's drain region,
    // no repacking — proving output-format == input-format.
    stage_layer(2);
    run_layer(WB2_EXT_BASE, OUT1_EXT_BASE, OUT2_EXT_BASE);
    check_layer(OUT2_EXT_BASE, "L2");

    if (errors==0)
      $display("TB tb_chain_conv: PASS (2-conv chain L1 %0d->%0d then L2 %0d->%0d; L1 HW output re-fed as L2 input via DMA round-trip, no repacking, both layers bit-exact ext->ext->ext)",
               ilc[1], ilc[0], c2c[1], c2c[0]);
    else
      $display("TB tb_chain_conv: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
