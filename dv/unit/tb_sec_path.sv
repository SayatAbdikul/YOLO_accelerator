//============================================================================
// tb_sec_path.sv — Phase-3 step-4c: the SECONDARY OPS through the buffer path.
// The four non-GEMM ops — maxpool, nearest-2x upsample, channel concat, and
// elementwise add — already bit-exact STANDALONE (tb_secondary), now run through
// the SAME integrated dataflow conv uses (minus the MAC array):
//
//   ext(in) ─DMA─▶ IBUF ─winform─▶ sec_engine ─drain─▶ out_stage ─▶ OBUF ─DMA─▶ ext(out)
//
// sec_engine wraps the verified per-lane primitives (maxpool_win/concat_rescale/
// eltwise_add) plus sbuf (the INT8 "small drain-path buffer"): POOL runs a per-
// lane running max across the KH·KW winform taps then drains; UP2 streams the
// WF_UP2 columns straight out; CONCAT rescales each input to the common scale and
// places it at its out_base channel slot; ELT loads operand A into sbuf then adds
// streaming operand B. Every op's drained [Cout/16, P, 16] tensor is the same
// channel-plane-major layout a conv layer emits, so these chain too. Each op is
// checked bit-exact vs argus.ops via dv/export_vectors.py. Run from repo root.
//============================================================================
module tb_sec_path import argus_pkg::*; ();
  localparam int N      = 16;
  localparam int K      = 16;
  localparam int PMAX   = 128;
  localparam int AW     = $clog2(PMAX);
  localparam int CW     = $clog2(PMAX+1);
  // winform / IBUF geometry
  localparam int IAW    = 12;
  localparam int COORD_W= 12;
  localparam int MAXPOS = 256;
  localparam int RD_LAT = 1;
  localparam int POSW   = $clog2(MAXPOS);
  // DMA / memory-port geometry
  localparam int EXT_AW = 16;
  localparam int LEN_W  = 16;
  localparam int OBAW   = 10;
  localparam int DWW    = N*ACT_W;       // 128-bit word
  // iverilog 10.3 won't bind module-level `import argus_pkg::*` symbols inside
  // task scopes; alias the package widths used in the tasks (see tb_chain_conv).
  localparam int ACTW   = ACT_W;

  // disjoint external-memory regions (xmem depth = DEPTH = 4096)
  localparam int POOL_IN = 0;            // 128 words
  localparam int UP_IN   = 128;          // 32
  localparam int CC_INA  = 160;          // 64
  localparam int CC_INB  = 224;          // 64
  localparam int EL_INA  = 288;          // 128
  localparam int EL_INB  = 416;          // 128
  localparam int POOL_OUT= 1024;         // 32
  localparam int UP_OUT  = 1088;         // 128
  localparam int CC_OUT  = 1280;         // 128
  localparam int EL_OUT  = 1536;         // 128

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  // ---- sec_engine control ----
  logic [1:0]          se_op;
  logic                se_load, se_first;
  logic                drain_go, drain_valid;
  logic [CW-1:0]       n_pos;
  logic [AW-1:0]       drain_pos;
  logic [N*ACT_W-1:0]  y_codes;
  logic signed [31:0]  cc_zin, cc_zout, cc_mant, cc_sh;
  logic signed [31:0]  ea_za, ea_zb, ea_zo, ea_am, ea_bm, ea_om, ea_ash, ea_bsh, ea_osh;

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

  // ---- DMA fill engine + generic memory port (read) ----
  logic                dma_start, dma_busy, dma_done;
  logic [EXT_AW-1:0]   dma_ext_base;
  logic [IAW-1:0]      dma_dst_base;
  logic [LEN_W-1:0]    dma_len;
  logic                mp_req_valid, mp_req_ready, mp_data_valid, mp_data_ready;
  logic [EXT_AW-1:0]   mp_req_addr;
  logic [LEN_W-1:0]    mp_req_len;
  logic [N*ACT_W-1:0]  mp_data;
  logic                dma_we_int;
  logic [IAW-1:0]      dma_waddr;
  logic [N*ACT_W-1:0]  dma_wdata;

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

  // ---- external memory (full-duplex: feature map in, result out) ----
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
    .dst_we(dma_we_int), .dst_waddr(dma_waddr), .dst_wdata(dma_wdata));

  sram_sp #(.DW(N*ACT_W), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(dma_we_int), .waddr(dma_waddr), .wdata(dma_wdata),
    .re(1'b1), .raddr(ib_addr), .rdata(ib_rdata));

  winform #(.NLANES(N), .IAW(IAW), .COORD_W(COORD_W), .MAXPOS(MAXPOS), .RD_LAT(RD_LAT)) u_wf (
    .clk(clk), .rst_n(rst_n), .start(wf_start), .busy(busy),
    .mode(mode), .kh(kh), .kw(kw), .stride(stride), .dil(dil),
    .pt(pt), .pl(pl), .Hin(Hin), .Win(Win), .Hout(Hout), .Wout(Wout),
    .ic_plane_base(ic_plane_base), .pad_value(pad_value),
    .ib_addr(ib_addr), .ib_rdata(ib_rdata),
    .col_valid(col_valid), .col_pos(col_pos), .col_last(col_last), .col_vec(col_vec));

  sec_engine #(.N(N), .PMAX(PMAX), .POSW(POSW)) u_se (
    .clk(clk), .rst_n(rst_n),
    .op(se_op), .load_en(se_load), .first_pass(se_first),
    .col_valid(col_valid), .col_pos(col_pos), .col_vec(col_vec),
    .cc_zin(cc_zin), .cc_zout(cc_zout), .cc_mant(cc_mant), .cc_sh(cc_sh),
    .ea_za(ea_za), .ea_zb(ea_zb), .ea_zo(ea_zo),
    .ea_am(ea_am), .ea_bm(ea_bm), .ea_om(ea_om),
    .ea_ash(ea_ash), .ea_bsh(ea_bsh), .ea_osh(ea_osh),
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

  // ---- golden vectors ----
  logic [31:0] spc [0:15], upc [0:15], ccc [0:15], elc [0:15];
  logic [31:0] ccp [0:15], elp [0:15];
  logic [31:0] cy  [0:4095];             // current op's expected, index c*P + p

  int errors, oct, pass, p, j, cyc, tap;
  int p_P, p_NPASS, p_nct, p_Hin, p_Win, p_KH, p_KW, p_str, p_Hout, p_Wout;
  int u_P, u_nct, u_Hin, u_Win, u_Hout, u_Wout;
  int c_P, c_nin, c_H, c_W;
  int e_P, e_nct, e_H, e_W;
  logic [DWW-1:0] got_word, exp_word;

  // ---- DMA fill IBUF[dst_base..] from external[ext_base..], nwords ----
  task fill_ibuf(input int ext_base, input int dst_base, input int nwords);
    begin
      dma_ext_base = ext_base[EXT_AW-1:0];
      dma_dst_base = dst_base[IAW-1:0];
      dma_len      = nwords[LEN_W-1:0];
      dma_start=1; @(negedge clk); dma_start=0;
      while (dma_busy) @(negedge clk);
      @(negedge clk);
    end
  endtask

  // ---- DMA drain OBUF[0..nwords) out to external[ext_base..] ----
  task drain_obuf(input int ext_base, input int nwords);
    begin
      dr_src_base='0;
      dr_ext_base=ext_base[EXT_AW-1:0];
      dr_len=nwords[LEN_W-1:0];
      dr_start=1; @(negedge clk); dr_start=0;
      while (dr_busy) @(negedge clk);
      @(negedge clk);
    end
  endtask

  // ---- one winform sweep (geometry already set); sec_engine consumes it ----
  task wf_sweep;
    begin
      wf_start=1; @(negedge clk); wf_start=0;
      while (busy) @(negedge clk);
      @(negedge clk);             // let the last sbuf/OBUF write settle
    end
  endtask

  // ---- compare the drained [noct, Pv, 16] tensor in ext-mem vs cy[c*Pv+p] ----
  task check_out(input int outx, input int noct, input int Pv, input string tag);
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

  // ================= POOL: 2x2 stride-2 maxpool ==================
  task run_pool;
    begin
      $readmemh("dv/unit/vectors/sp_y.hex", cy);
      p_P=spc[0]; p_NPASS=spc[1]; p_nct=spc[2]; p_Hin=spc[3]; p_Win=spc[4];
      p_KH=spc[5]; p_KW=spc[6]; p_str=spc[7]; p_Hout=spc[9]; p_Wout=spc[10];
      fill_ibuf(POOL_IN, 0, p_nct*p_Hin*p_Win);
      se_op=2'd0;
      for (oct=0; oct<p_nct; oct=oct+1) begin
        for (pass=0; pass<p_NPASS; pass=pass+1) begin
          tap=pass;                              // pool: NPASS = KH*KW, no ic reduction
          mode=1'b0; kh=tap/p_KW; kw=tap%p_KW;
          stride=p_str[3:0]; dil=1; pt='0; pl='0;
          Hin=p_Hin[COORD_W-1:0]; Win=p_Win[COORD_W-1:0];
          Hout=p_Hout[COORD_W-1:0]; Wout=p_Wout[COORD_W-1:0];
          ic_plane_base=(oct*(p_Hin*p_Win));
          pad_value=8'sh80;                      // INT8_MIN sentinel
          se_load=1; se_first=(pass==0);
          wf_sweep;
        end
        se_load=0;
        out_base=(oct*p_P);
        n_pos=p_P[CW-1:0];
        drain_go=1; @(negedge clk); drain_go=0;
        for (cyc=0; cyc<p_P+8; cyc=cyc+1) @(negedge clk);
      end
      drain_obuf(POOL_OUT, p_nct*p_P);
      check_out(POOL_OUT, p_nct, p_P, "POOL");
    end
  endtask

  // ================= UP2: nearest-2x upsample ==================
  task run_up2;
    begin
      $readmemh("dv/unit/vectors/up_y.hex", cy);
      u_P=upc[0]; u_nct=upc[1]; u_Hin=upc[2]; u_Win=upc[3]; u_Hout=upc[4]; u_Wout=upc[5];
      fill_ibuf(UP_IN, 0, u_nct*u_Hin*u_Win);
      se_op=2'd1; se_load=0; se_first=0;
      for (oct=0; oct<u_nct; oct=oct+1) begin
        mode=1'b1; kh='0; kw='0; stride=4'd1; dil=1; pt='0; pl='0;
        Hin=u_Hin[COORD_W-1:0]; Win=u_Win[COORD_W-1:0];
        Hout=u_Hout[COORD_W-1:0]; Wout=u_Wout[COORD_W-1:0];
        ic_plane_base=(oct*(u_Hin*u_Win)); pad_value='0;
        out_base=(oct*u_P);                      // stream-drive drain lands here
        wf_sweep;
      end
      drain_obuf(UP_OUT, u_nct*u_P);
      check_out(UP_OUT, u_nct, u_P, "UP2");
    end
  endtask

  // ================= CONCAT: two 16-ch inputs -> 32-ch ==================
  task run_concat;
    begin
      $readmemh("dv/unit/vectors/cci_y.hex", cy);
      c_P=ccc[0]; c_nin=ccc[1]; c_H=ccc[2]; c_W=ccc[3];
      fill_ibuf(CC_INA, 0,        c_H*c_W);      // input A -> IBUF[0..]
      fill_ibuf(CC_INB, c_H*c_W,  c_H*c_W);      // input B -> IBUF[H*W..]
      se_op=2'd2; se_load=0; se_first=0;
      cc_zout=$signed(ccp[6]);
      mode=1'b0; kh='0; kw='0; stride=4'd1; dil=1; pt='0; pl='0;
      Hin=c_H[COORD_W-1:0]; Win=c_W[COORD_W-1:0];
      Hout=c_H[COORD_W-1:0]; Wout=c_W[COORD_W-1:0];
      pad_value='0;
      // input A -> out channels [0,16): out_base 0
      cc_zin=$signed(ccp[0]); cc_mant=$signed(ccp[1]); cc_sh=$signed(ccp[2]);
      ic_plane_base='0; out_base='0;
      wf_sweep;
      // input B -> out channels [16,32): out_base P
      cc_zin=$signed(ccp[3]); cc_mant=$signed(ccp[4]); cc_sh=$signed(ccp[5]);
      ic_plane_base=(c_H*c_W); out_base=c_P[OBAW-1:0];
      wf_sweep;
      drain_obuf(CC_OUT, c_nin*c_P);
      check_out(CC_OUT, c_nin, c_P, "CONCAT");
    end
  endtask

  // ================= ELT: TFLite scale-aligned add ==================
  task run_elt;
    begin
      $readmemh("dv/unit/vectors/eli_y.hex", cy);
      e_P=elc[0]; e_nct=elc[1]; e_H=elc[2]; e_W=elc[3];
      ea_za=$signed(elp[0]); ea_zb=$signed(elp[1]); ea_zo=$signed(elp[2]);
      ea_am=$signed(elp[3]); ea_bm=$signed(elp[4]); ea_om=$signed(elp[5]);
      ea_ash=$signed(elp[6]); ea_bsh=$signed(elp[7]); ea_osh=$signed(elp[8]);
      fill_ibuf(EL_INA, 0,               e_nct*e_H*e_W);   // A -> IBUF[0..]
      fill_ibuf(EL_INB, e_nct*e_H*e_W,   e_nct*e_H*e_W);   // B -> IBUF[A..]
      se_op=2'd3;
      mode=1'b0; kh='0; kw='0; stride=4'd1; dil=1; pt='0; pl='0;
      Hin=e_H[COORD_W-1:0]; Win=e_W[COORD_W-1:0];
      Hout=e_H[COORD_W-1:0]; Wout=e_W[COORD_W-1:0];
      pad_value='0;
      for (oct=0; oct<e_nct; oct=oct+1) begin
        // sweep 1: load operand A[oct] into sbuf
        se_load=1; se_first=0;
        ic_plane_base=(oct*(e_H*e_W));
        wf_sweep;
        // sweep 2: stream operand B[oct], add, drain to out_base = oct*P
        se_load=0;
        ic_plane_base=(e_nct*e_H*e_W + oct*(e_H*e_W));
        out_base=(oct*e_P);
        wf_sweep;
      end
      drain_obuf(EL_OUT, e_nct*e_P);
      check_out(EL_OUT, e_nct, e_P, "ELTADD");
    end
  endtask

  initial begin
    errors=0;
    se_op=0; se_load=0; se_first=0; drain_go=0; n_pos=0;
    cc_zin=0; cc_zout=0; cc_mant=0; cc_sh=0;
    ea_za=0; ea_zb=0; ea_zo=0; ea_am=0; ea_bm=0; ea_om=0; ea_ash=0; ea_bsh=0; ea_osh=0;
    wf_start=0; mode=0; kh=0; kw=0; stride=1; dil=1; pt=0; pl=0;
    Hin=0; Win=0; Hout=0; Wout=0; ic_plane_base=0; pad_value=0;
    dma_start=0; dma_ext_base=0; dma_dst_base=0; dma_len=0;
    out_base=0; dr_start=0; dr_ext_base=0; dr_src_base=0; dr_len=0;

    $readmemh("dv/unit/vectors/sp_counts.hex",  spc);
    $readmemh("dv/unit/vectors/up_counts.hex",  upc);
    $readmemh("dv/unit/vectors/cci_counts.hex", ccc);
    $readmemh("dv/unit/vectors/cci_params.hex", ccp);
    $readmemh("dv/unit/vectors/eli_counts.hex", elc);
    $readmemh("dv/unit/vectors/eli_params.hex", elp);

    // each op's input image(s) into external memory at its region base
    $readmemh("dv/unit/vectors/sp_ibuf.hex", u_pump.xmem, POOL_IN);
    $readmemh("dv/unit/vectors/up_ibuf.hex", u_pump.xmem, UP_IN);
    $readmemh("dv/unit/vectors/cci_a.hex",   u_pump.xmem, CC_INA);
    $readmemh("dv/unit/vectors/cci_b.hex",   u_pump.xmem, CC_INB);
    $readmemh("dv/unit/vectors/eli_a.hex",   u_pump.xmem, EL_INA);
    $readmemh("dv/unit/vectors/eli_b.hex",   u_pump.xmem, EL_INB);

    rst_n=0; @(negedge clk); @(negedge clk); rst_n=1; @(negedge clk);

    run_pool;
    run_up2;
    run_concat;
    run_elt;

    if (errors==0)
      $display("TB tb_sec_path: PASS (secondary ops through the buffer path: maxpool 2x2s2 + nearest-2x upsample + concat 2->1 + eltwise-add, all ext->IBUF->winform->sec_engine->OBUF->ext bit-exact)");
    else
      $display("TB tb_sec_path: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
