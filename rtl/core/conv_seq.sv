//============================================================================
// conv_seq.sv — Phase-4 step 4.3 (+ W-axis tiling): the conv descriptor
// sequencer with FULL 2-D SPATIAL TILING for output footprints
// P = Hout*Wout > PMAX.
//
// Step 4.3 tiled only the H axis (tile_h rows x FULL Wout), which covers
// nano_yolo (Wout<=PMAX). Real models (v3/v4-tiny at 416x416) have Wout>>PMAX,
// so the W axis must tile too. The compiler already emits both fields
// (_tile: tw=min(Wout,128), th=128//tw), e.g. Wout>128 -> tile_w=128, tile_h=1.
//
// The output is split into a 2-D grid of tiles, tile_h rows x tile_w cols, and
// the proven single-tile conv schedule runs once per tile so each tile
// accumulates th*tw <= PMAX positions:
//
//   fill WBUF once (weights are resident across all tiles)
//   for ti (r0 = ti*tile_h, th rows):
//     for tj (c0 = tj*tile_w, tw cols):
//       DMA-fill the 2-D HALOED input band for THIS tile into IBUF: the conv
//          window reaches (K-1)*dil beyond the tile in BOTH axes, so the band is
//          rows [r0*s-pad .. (r0+th-1)*s+(K-1)*dil-pad] x cols [c0*s-pad ..
//          (c0+tw-1)*s+(K-1)*dil-pad], each CLAMPED to the real image. When the
//          band spans full image width (cols_loaded==Win) it is ONE contiguous
//          burst per channel-tile (== the H-only fast path); when narrower it is
//          one burst per band row (rows_loaded bursts of cols_loaded) — the DMA
//          engine and io_link stay 1-D and UNCHANGED, the FSM loops the rows.
//       prologue prep+swap weight group 0
//       for oct: per pass winform sweep (Hin=rows_loaded, Win=cols_loaded,
//          Hout=th, Wout=tw, pt=top_pad, pl=left_pad, ic_plane_base=ict*band_stride)
//          -> conv_engine ; drain th*tw to OBUF
//       for oct: DMA-drain OBUF[oct*Ptile) -> out_addr + oct*Hout*Wout + r0*Wout
//          + c0 ; full-width output (tw==Wout) is ONE burst of th*tw, else one
//          burst per output row (th bursts of tw at ext stride Wout).
//
// HALO/edge math is symmetric in H and W (all from descriptor fields, no div):
//   th = min(tile_h, Hout-r0)         tw = min(tile_w, Wout-c0)
//   g_lo = r0*s-pad                   gll = c0*s-pad
//   g_hi = (r0+th-1)*s+(K-1)*dil-pad  glh = (c0+tw-1)*s+(K-1)*dil-pad
//   load_lo/hi = clamp to [0,Hin-1]   load_col_lo/hi = clamp to [0,Win-1]
//   rows_loaded, top_pad=load_lo-g_lo cols_loaded, left_pad=load_col_lo-gll
// Feeding winform Hin=rows_loaded/Win=cols_loaded with pt/pl makes its
// iy<0||iy>=Hin / ix<0||ix>=Win OOB test fire EXACTLY at the true image edge,
// while interior tiles read real neighbour rows/cols (the halo).
//
// winform / conv_engine / wbuf_loader / dma_fill / dma_drain / out_stage are
// UNCHANGED — this FSM only drives them. The W-untiled case (tile_w==0 or
// tile_w>=Wout) keeps tw=Wout for every tile, so wtiled is 0 and the fill/drain
// collapse to the exact step-4.3 single-burst path: tb_seq_conv /
// tb_seq_subgraph / tb_seq_tiled / tb_argus_nano stay bit-identical.
//
// Quant sideband (za pad value, z_out, the activation LUT, per-oc requant
// params) is supplied around the FSM as before (cur_oct selects per-oc params).
//
// Behavioural/area note: the tile-geometry derivation uses a few multiplies in
// short derive-pipelines (S_DRV*/S_TD*) — functional-first; a gate-lean
// datapath (counters instead of multipliers) is a later refinement.
//============================================================================
module conv_seq
  import argus_pkg::*;
#(
  parameter int N       = ARRAY_N,
  parameter int K       = ARRAY_K,
  parameter int PMAX    = 128,
  parameter int IAW     = 12,            // IBUF / winform address width
  parameter int COORD_W = 12,            // winform coordinate width
  parameter int EXT_AW  = 16,            // memory-port (external) address width
  parameter int LEN_W   = 16,            // DMA burst length width
  parameter int WB_AW   = 11,            // WBUF address width
  parameter int OBAW    = 10,            // OBUF address width
  parameter int REC_BITS= 384
)(
  input  logic                    clk,
  input  logic                    rst_n,
  // ---- command ----
  input  logic                    start,        // pulse: run the descriptor in `rec`
  input  logic [REC_BITS-1:0]     rec,
  input  logic signed [ACT_W-1:0] za,           // input zero-point (conv pad value)
  output logic                    busy,
  output logic                    done,         // 1-cycle pulse when the layer is done
  // ---- DMA fill (IBUF / WBUF) ----
  output logic                    dma_start,
  input  logic                    dma_busy,
  input  logic                    dma_done,
  output logic [EXT_AW-1:0]       dma_ext_base,
  output logic [IAW-1:0]          dma_dst_base,
  output logic [LEN_W-1:0]        dma_len,
  output logic                    fill_wb,      // 0=IBUF, 1=WBUF destination
  // ---- weight double-buffer loader ----
  output logic                    wl_prep,
  output logic                    wl_swap,
  input  logic                    wl_ready,
  output logic [WB_AW-1:0]        wl_src_base,
  // ---- winform sweep ----
  output logic                    wf_start,
  input  logic                    wf_busy,
  output logic                    wf_mode,
  output logic [3:0]              wf_kh,
  output logic [3:0]              wf_kw,
  output logic [3:0]              wf_stride,
  output logic [3:0]              wf_dil,
  output logic signed [COORD_W-1:0] wf_pt,
  output logic signed [COORD_W-1:0] wf_pl,
  output logic [COORD_W-1:0]      wf_Hin,
  output logic [COORD_W-1:0]      wf_Win,
  output logic [COORD_W-1:0]      wf_Hout,
  output logic [COORD_W-1:0]      wf_Wout,
  output logic [IAW-1:0]          wf_icpb,      // ic_plane_base
  output logic signed [ACT_W-1:0] wf_pad_value,
  // ---- conv_engine pass / drain ----
  output logic                    pass_start,
  output logic                    first_pass,
  output logic                    en,
  output logic                    drain_go,
  output logic [$clog2(PMAX+1)-1:0] n_pos,
  output logic [OBAW-1:0]         out_base,
  output logic [11:0]             cur_oct,      // selects per-oc requant params
  // ---- DMA drain (OBUF -> external) ----
  output logic                    dr_start,
  input  logic                    dr_busy,
  input  logic                    dr_done,
  output logic [EXT_AW-1:0]       dr_ext_base,
  output logic [OBAW-1:0]         dr_src_base,
  output logic [LEN_W-1:0]        dr_len
);
  localparam int CW     = $clog2(PMAX+1);        // n_pos width (matches conv_engine)
  localparam int L      = K + N - 1;             // array pipeline drain length
  localparam int NWORDS = (N*K*W_W) / (N*ACT_W); // WBUF words per weight tile (16)
  localparam int SW     = 24;                     // signed tile-geometry arithmetic width

  // ------------------------------------------------------------------------
  // Decode the descriptor (combinational).
  // ------------------------------------------------------------------------
  logic [3:0]  d_op;
  logic [11:0] d_cin, d_cout, d_hin, d_win, d_hout, d_wout;
  logic [2:0]  d_k;
  logic [1:0]  d_stride, d_pad, d_dil, d_als;
  logic [7:0]  d_th, d_tw, d_tc, d_flags;
  logic [31:0] d_ina, d_ina2, d_wa, d_outa, d_ba, d_ra;

  descriptor #(.REC_BITS(REC_BITS)) u_dec (
    .rec(rec),
    .op(d_op), .cin(d_cin), .cout(d_cout), .hin(d_hin), .win(d_win),
    .hout(d_hout), .wout(d_wout), .k(d_k), .stride(d_stride), .pad(d_pad),
    .dilation(d_dil), .act_lut_sel(d_als),
    .tile_h(d_th), .tile_w(d_tw), .tile_c(d_tc), .flags(d_flags),
    .in_addr(d_ina), .in_addr2(d_ina2), .w_addr(d_wa),
    .out_addr(d_outa), .bias_addr(d_ba), .req_addr(d_ra));

  // ------------------------------------------------------------------------
  // Derived loop bounds (registered in the S_DRV* pipeline at `start`).
  // ------------------------------------------------------------------------
  logic [8:0]   nct, noct;        // ceil(cin/16), ceil(cout/16)
  logic [8:0]   nctm1, octm1;     // nct-1, noct-1
  logic [3:0]   kmax;             // k-1
  logic [5:0]   kk;               // k*k
  logic [14:0]  npass;            // kk*nct
  logic [23:0]  ngroup;           // noct*npass
  logic [23:0]  hw;               // hin*win  (input plane stride, ext words)
  logic [23:0]  hwout;            // hout*wout(output plane stride per oc, ext words)
  logic [27:0]  wbwords;          // ngroup*16
  logic [3:0]   stride_r, dil_r;  // held strides
  logic [1:0]   pad_r;
  logic [7:0]   kdil;             // (k-1)*dil  (max input reach of the kernel)
  logic [11:0]  Hin_r, Win_r, Hout_r, Wout_r;
  logic [11:0]  th_eff;           // effective tile height (== Hout when untiled)
  logic [11:0]  tw_eff;           // effective tile width  (== Wout when untiled)

  // ceil(x/16) helpers (zero-extended so the +15 cannot overflow)
  wire [12:0] cin_c  = ({1'b0, d_cin}  + 13'd15) >> 4;
  wire [12:0] cout_c = ({1'b0, d_cout} + 13'd15) >> 4;
  // effective tile dims: 0 or >=dim => one tile on that axis (== step 4.3 in H,
  // un-W-tiled in W)
  wire        h_untiled = (d_th == 8'd0) || ({4'b0, d_th} >= d_hout);
  wire        w_untiled = (d_tw == 8'd0) || ({4'b0, d_tw} >= d_wout);
  wire [11:0] th_eff_w  = h_untiled ? d_hout : {4'b0, d_th};
  wire [11:0] tw_eff_w  = w_untiled ? d_wout : {4'b0, d_tw};

  // ------------------------------------------------------------------------
  // Tile state (per spatial tile). H axis = rows, W axis = cols.
  // ------------------------------------------------------------------------
  logic [11:0]  r0, c0;           // output row/col base of the current tile
  logic [11:0]  th, tw;           // rows/cols in the current tile
  logic [11:0]  re_, ce_;         // r0+th-1, c0+tw-1 (last out row/col)
  logic         last_htile, last_wtile;
  logic [15:0]  rs0, rse, cs0, cse;          // r0*s, re_*s, c0*s, ce_*s
  logic signed [SW-1:0] glo_s, ghi_s;        // first/last input ROW of the field
  logic signed [SW-1:0] gll_s, glh_s;        // first/last input COL of the field
  logic [13:0]  load_lo, load_hi;            // clamped row-band bounds
  logic [13:0]  load_col_lo, load_col_hi;    // clamped col-band bounds
  logic [13:0]  rows_loaded, cols_loaded;    // band height / width
  logic [13:0]  top_pad, left_pad;           // pad rows/cols at the band top/left
  logic [23:0]  band_stride;     // rows_loaded*cols_loaded (IBUF plane stride/len)
  logic [23:0]  plane_off;       // load_lo*Win + load_col_lo (band TL in the plane)
  logic [23:0]  r0W;             // r0*Wout (ext row offset into the output plane)
  logic [23:0]  Ptile;          // th*tw (positions this tile, <= PMAX)
  logic         wtiled;          // this tile is narrower than full image width

  // ------------------------------------------------------------------------
  // Inner loop state.
  // ------------------------------------------------------------------------
  logic [8:0]   oct;              // 0..noct-1
  logic [3:0]   kh, kw;           // 0..k-1
  logic [8:0]   ict;              // 0..nct-1 (compute pass channel-tile)
  logic [8:0]   ictf;             // 0..nct-1 (band-fill channel-tile)
  logic [8:0]   octd;             // 0..noct-1 (output-drain oc_tile)
  logic [13:0]  fy;               // band-fill row counter (within a band)
  logic [13:0]  oy_d;             // output-drain row counter (within a tile)
  logic [23:0]  gcnt;             // flat group index = oct*npass + pass
  logic [15:0]  wcnt;             // generic cycle-wait down-counter

  wire last_ict = (ict == nctm1);
  wire last_kw  = (kw  == kmax);
  wire last_kh  = (kh  == kmax);
  wire pass_last_for_oct = last_ict & last_kw & last_kh;
  wire last_oct = (oct == octm1);
  wire is_first_pass = (kh == 4'd0) & (kw == 4'd0) & (ict == 9'd0);
  wire prefetch_en = ((gcnt + 24'd1) < ngroup);
  wire [13:0] th14 = {2'b0, th};
  wire last_fill_row = ~wtiled | (fy   == (rows_loaded - 14'd1));
  wire last_drn_row  = ~wtiled | (oy_d == (th14        - 14'd1));

  // combinational (wide temp + slice) helpers
  wire [27:0] next_tword = {(gcnt + 24'd1), {$clog2(NWORDS){1'b0}}};   // (g+1)*16
  wire [32:0] ictBand    = ict  * band_stride;          // ic_plane_base this pass
  wire [32:0] octPtile   = oct  * Ptile;                // OBUF base for this oc_tile
  wire [32:0] octdPt     = octd * Ptile;                // OBUF drain source base
  wire [32:0] octdHW     = octd * hwout;                // oc_tile output-plane offset
  // band fill: ext = in_addr + ictf*hw + plane_off + fy*Win ; dst = ictf*bs + fy*cols
  wire [32:0] ictfHW     = ictf * hw;
  wire [25:0] fyWin      = fy   * Win_r;
  wire [27:0] fyCols     = fy   * cols_loaded;
  wire [33:0] bandExt    = {1'b0, d_ina} + {1'b0, ictfHW} + {10'b0, plane_off} + {8'b0, fyWin};
  wire [32:0] ictfBS     = ictf * band_stride;
  wire [33:0] bandDst    = {1'b0, ictfBS} + {6'b0, fyCols};
  // drain: ext = out_addr + octd*hwout + r0W + c0 + oy_d*Wout ; src = octd*Ptile + oy_d*tw
  wire [25:0] oyWout     = oy_d * Wout_r;
  wire [25:0] oyTw       = oy_d * tw;
  wire [33:0] octdExt    = {1'b0, d_outa} + {1'b0, octdHW} + {10'b0, r0W}
                            + {22'b0, c0} + {8'b0, oyWout};
  wire [33:0] octdSrc    = {1'b0, octdPt} + {8'b0, oyTw};

  // ------------------------------------------------------------------------
  // FSM.
  // ------------------------------------------------------------------------
  localparam logic [5:0]
    S_IDLE   =6'd0,  S_DRV1   =6'd1,  S_DRV2   =6'd2,  S_DRV3   =6'd3,  S_DRV4 =6'd4,
    S_FWB_GO =6'd5,  S_FWB_W  =6'd6,
    S_TD1    =6'd7,  S_TD2    =6'd8,  S_TD3    =6'd9,  S_TD4    =6'd10, S_TD5  =6'd11,
    S_TD6    =6'd12, S_TD7    =6'd13,
    S_FIB_SET=6'd14, S_FIB_GO =6'd15, S_FIB_W  =6'd16, S_FIB_NX =6'd17,
    S_PRO_PREP=6'd18,S_PRO_W  =6'd19, S_PRO_SWAP=6'd20,
    S_P_START=6'd21, S_P_PREF =6'd22, S_P_WFSET=6'd23, S_P_WFGO =6'd24, S_P_WFW=6'd25,
    S_P_WFDR =6'd26, S_P_SWAPW=6'd27, S_P_SWAP =6'd28, S_P_NEXT =6'd29,
    S_DR_GO  =6'd30, S_DR_W   =6'd31, S_OCT_NX =6'd32,
    S_OUT_SET=6'd33, S_OUT_GO =6'd34, S_OUT_W  =6'd35, S_OUT_NX =6'd36,
    S_TILE_NX=6'd37, S_DONE   =6'd38;

  logic [5:0] state;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE;
      nct<='0; noct<='0; nctm1<='0; octm1<='0; kmax<='0; kk<='0;
      npass<='0; ngroup<='0; hw<='0; hwout<='0; wbwords<='0;
      stride_r<='0; dil_r<='0; pad_r<='0; kdil<='0;
      Hin_r<='0; Win_r<='0; Hout_r<='0; Wout_r<='0; th_eff<='0; tw_eff<='0;
      r0<='0; c0<='0; th<='0; tw<='0; re_<='0; ce_<='0;
      last_htile<=1'b0; last_wtile<=1'b0; rs0<='0; rse<='0; cs0<='0; cse<='0;
      glo_s<='0; ghi_s<='0; gll_s<='0; glh_s<='0;
      load_lo<='0; load_hi<='0; load_col_lo<='0; load_col_hi<='0;
      rows_loaded<='0; cols_loaded<='0; top_pad<='0; left_pad<='0;
      band_stride<='0; plane_off<='0; r0W<='0; Ptile<='0; wtiled<=1'b0;
      oct<='0; kh<='0; kw<='0; ict<='0; ictf<='0; octd<='0; fy<='0; oy_d<='0;
      gcnt<='0; wcnt<='0;
      dma_ext_base<='0; dma_dst_base<='0; dma_len<='0; fill_wb<=1'b0;
      wl_src_base<='0;
      wf_kh<='0; wf_kw<='0; wf_stride<='0; wf_dil<='0; wf_pt<='0; wf_pl<='0;
      wf_Hin<='0; wf_Win<='0; wf_Hout<='0; wf_Wout<='0; wf_icpb<='0; wf_pad_value<='0;
      n_pos<='0; out_base<='0;
      dr_ext_base<='0; dr_src_base<='0; dr_len<='0;
    end else begin
      case (state)
        // ---- accept a command, derive the layer constants ----
        S_IDLE: if (start) begin
          nct    <= cin_c[8:0];
          noct   <= cout_c[8:0];
          kk     <= {3'b0, d_k} * {3'b0, d_k};
          hw     <= d_hin * d_win;
          kmax   <= {1'b0, d_k} - 4'd1;
          stride_r <= {2'b0, d_stride};
          dil_r    <= {2'b0, d_dil};
          pad_r    <= d_pad;
          Hin_r  <= d_hin;  Win_r <= d_win;  Hout_r <= d_hout;  Wout_r <= d_wout;
          th_eff <= th_eff_w;
          tw_eff <= tw_eff_w;
          state  <= S_DRV1;
        end
        S_DRV1: begin
          npass   <= kk * nct;
          nctm1   <= nct  - 9'd1;
          octm1   <= noct - 9'd1;
          hwout   <= Hout_r * Wout_r;
          kdil    <= kmax * dil_r;                       // (k-1)*dil  (4b*4b -> 8b)
          state   <= S_DRV2;
        end
        S_DRV2: begin
          ngroup <= noct * npass;
          state  <= S_DRV3;
        end
        S_DRV3: begin
          wbwords <= {ngroup, 4'd0};                     // ngroup*16
          // layer-constant winform geometry (per-tile geometry set in S_TD*)
          wf_stride <= stride_r;
          wf_dil    <= dil_r;
          wf_pad_value <= za;
          state <= S_DRV4;
        end
        S_DRV4: begin
          // WBUF fill descriptor — weights are loaded ONCE (resident across tiles)
          dma_ext_base <= d_wa[EXT_AW-1:0];
          dma_dst_base <= '0;
          dma_len      <= wbwords[LEN_W-1:0];
          fill_wb      <= 1'b1;
          r0           <= '0;  c0 <= '0;                 // first tile
          state <= S_FWB_GO;
        end

        // ---- fill all weight tiles into WBUF (once) ----
        S_FWB_GO: state <= S_FWB_W;
        S_FWB_W:  if (dma_done) begin fill_wb <= 1'b0; state <= S_TD1; end

        // ---- per-tile geometry derive (H + W, symmetric) ----
        S_TD1: begin
          th         <= (th_eff < (Hout_r - r0)) ? th_eff : (Hout_r - r0);
          last_htile <= (th_eff >= (Hout_r - r0));
          rs0        <= r0 * stride_r;                   // 12b*4b -> 16b
          tw         <= (tw_eff < (Wout_r - c0)) ? tw_eff : (Wout_r - c0);
          last_wtile <= (tw_eff >= (Wout_r - c0));
          cs0        <= c0 * stride_r;
          state      <= S_TD2;
        end
        S_TD2: begin
          re_   <= r0 + th - 12'd1;
          ce_   <= c0 + tw - 12'd1;
          Ptile <= th * tw;
          r0W   <= r0 * Wout_r;
          glo_s <= $signed({{(SW-16){1'b0}}, rs0}) - $signed({{(SW-2){1'b0}}, pad_r});
          gll_s <= $signed({{(SW-16){1'b0}}, cs0}) - $signed({{(SW-2){1'b0}}, pad_r});
          wtiled<= (tw != Wout_r);
          state <= S_TD3;
        end
        S_TD3: begin
          rse         <= re_ * stride_r;
          cse         <= ce_ * stride_r;
          load_lo     <= glo_s[SW-1] ? 14'd0 : glo_s[13:0];
          top_pad     <= glo_s[SW-1] ? (-glo_s[13:0]) : 14'd0;
          load_col_lo <= gll_s[SW-1] ? 14'd0 : gll_s[13:0];
          left_pad    <= gll_s[SW-1] ? (-gll_s[13:0]) : 14'd0;
          state       <= S_TD4;
        end
        S_TD4: begin
          ghi_s <= $signed({{(SW-16){1'b0}}, rse}) + $signed({{(SW-8){1'b0}}, kdil})
                     - $signed({{(SW-2){1'b0}}, pad_r});
          glh_s <= $signed({{(SW-16){1'b0}}, cse}) + $signed({{(SW-8){1'b0}}, kdil})
                     - $signed({{(SW-2){1'b0}}, pad_r});
          state <= S_TD5;
        end
        S_TD5: begin
          load_hi     <= (ghi_s >= $signed({{(SW-12){1'b0}}, Hin_r}))
                           ? {2'b0, (Hin_r - 12'd1)} : ghi_s[13:0];
          load_col_hi <= (glh_s >= $signed({{(SW-12){1'b0}}, Win_r}))
                           ? {2'b0, (Win_r - 12'd1)} : glh_s[13:0];
          state       <= S_TD6;
        end
        S_TD6: begin
          rows_loaded <= load_hi     - load_lo     + 14'd1;
          cols_loaded <= load_col_hi - load_col_lo + 14'd1;
          state       <= S_TD7;
        end
        S_TD7: begin
          band_stride <= rows_loaded * cols_loaded;
          plane_off   <= (load_lo * Win_r) + {10'b0, load_col_lo};
          wf_Hin   <= rows_loaded[COORD_W-1:0];
          wf_Win   <= cols_loaded[COORD_W-1:0];
          wf_Hout  <= th[COORD_W-1:0];
          wf_Wout  <= tw[COORD_W-1:0];
          wf_pt    <= $signed(top_pad[COORD_W-1:0]);
          wf_pl    <= $signed(left_pad[COORD_W-1:0]);
          n_pos    <= Ptile[CW-1:0];
          ictf     <= '0;
          fy       <= '0;
          state    <= S_FIB_SET;
        end

        // ---- DMA-fill the haloed input band (one burst per channel-tile, or
        //      one burst per band row when the tile is narrower than full width) ----
        S_FIB_SET: begin
          dma_ext_base <= bandExt[EXT_AW-1:0];
          dma_dst_base <= bandDst[IAW-1:0];
          dma_len      <= wtiled ? {{(LEN_W-14){1'b0}}, cols_loaded}
                                 : band_stride[LEN_W-1:0];
          fill_wb      <= 1'b0;
          state        <= S_FIB_GO;
        end
        S_FIB_GO: state <= S_FIB_W;
        S_FIB_W:  if (dma_done) state <= S_FIB_NX;
        S_FIB_NX: if (!last_fill_row) begin
                    fy    <= fy + 14'd1;
                    state <= S_FIB_SET;
                  end else begin
                    fy <= '0;
                    if (ictf == nctm1) begin
                      wl_src_base <= '0;       // settle prologue source BEFORE wl_prep
                      state       <= S_PRO_PREP;
                    end else begin
                      ictf  <= ictf + 9'd1;
                      state <= S_FIB_SET;
                    end
                  end

        // ---- prologue: prep+swap weight group 0 (per tile) ----
        S_PRO_PREP: begin wl_src_base <= '0; state <= S_PRO_W; end
        S_PRO_W:    if (wl_ready) state <= S_PRO_SWAP;
        S_PRO_SWAP: begin
          oct<='0; kh<='0; kw<='0; ict<='0; gcnt<='0;
          state <= S_P_START;
        end

        // ---- per-pass compute (double-buffered) ----
        S_P_START: begin
          wl_src_base <= next_tword[WB_AW-1:0];
          state <= S_P_PREF;
        end
        S_P_PREF: state <= S_P_WFSET;             // wl_prep pulse (gated by prefetch_en)
        S_P_WFSET: begin
          wf_kh   <= kh;
          wf_kw   <= kw;
          wf_icpb <= ictBand[IAW-1:0];
          state   <= S_P_WFGO;
        end
        S_P_WFGO: state <= S_P_WFW;                // wf_start pulse, en high
        S_P_WFW:  if (!wf_busy) begin
          wcnt  <= L[15:0] + 16'd1;
          state <= S_P_WFDR;
        end
        S_P_WFDR: if (wcnt == 16'd0) state <= prefetch_en ? S_P_SWAPW : S_P_NEXT;
                  else wcnt <= wcnt - 16'd1;
        S_P_SWAPW: if (wl_ready) state <= S_P_SWAP;
        S_P_SWAP:  state <= S_P_NEXT;
        S_P_NEXT: begin
          if (!pass_last_for_oct) begin
            gcnt <= gcnt + 24'd1;
            if (!last_ict)      ict <= ict + 9'd1;
            else begin
              ict <= '0;
              if (!last_kw)     kw  <= kw + 4'd1;
              else begin kw <= '0; kh <= kh + 4'd1; end
            end
            state <= S_P_START;
          end else begin
            out_base <= octPtile[OBAW-1:0];        // drain this oc_tile at oct*Ptile
            state <= S_DR_GO;
          end
        end

        // ---- drain this oc_tile's 16 channels (Ptile positions) to OBUF ----
        S_DR_GO: begin wcnt <= Ptile[15:0] + 16'd7; state <= S_DR_W; end
        S_DR_W:  if (wcnt == 16'd0) state <= S_OCT_NX;
                 else wcnt <= wcnt - 16'd1;
        S_OCT_NX: begin
          if (last_oct) begin octd <= '0; oy_d <= '0; state <= S_OUT_SET; end
          else begin
            oct  <= oct + 9'd1;
            gcnt <= gcnt + 24'd1;                  // first group of the next oc_tile
            kh<='0; kw<='0; ict<='0;
            state <= S_P_START;
          end
        end

        // ---- DMA-drain each oc_tile to its strided slot in the output tensor
        //      (one burst when full-width, else one burst per output row) ----
        S_OUT_SET: begin
          dr_src_base <= octdSrc[OBAW-1:0];
          dr_ext_base <= octdExt[EXT_AW-1:0];
          dr_len      <= wtiled ? {{(LEN_W-12){1'b0}}, tw} : Ptile[LEN_W-1:0];
          state       <= S_OUT_GO;
        end
        S_OUT_GO: state <= S_OUT_W;                // dr_start pulse
        S_OUT_W:  if (dr_done) state <= S_OUT_NX;
        S_OUT_NX: if (!last_drn_row) begin
                    oy_d  <= oy_d + 14'd1;
                    state <= S_OUT_SET;
                  end else begin
                    oy_d <= '0;
                    if (octd == octm1) state <= S_TILE_NX;
                    else begin octd <= octd + 9'd1; state <= S_OUT_SET; end
                  end

        // ---- advance to the next spatial tile (W inner, H outer) ----
        S_TILE_NX: if (last_wtile && last_htile) state <= S_DONE;
                   else if (!last_wtile) begin c0 <= c0 + tw; state <= S_TD1; end
                   else begin c0 <= '0; r0 <= r0 + th; state <= S_TD1; end

        S_DONE: state <= S_IDLE;
        default: state <= S_IDLE;
      endcase
    end
  end

  // ------------------------------------------------------------------------
  // Moore-decoded strobe / level outputs (glitch-free off the state register).
  // ------------------------------------------------------------------------
  assign dma_start    = (state == S_FWB_GO) | (state == S_FIB_GO);
  assign dr_start     = (state == S_OUT_GO);
  assign wl_prep      = (state == S_PRO_PREP) | ((state == S_P_PREF) & prefetch_en);
  assign wl_swap      = (state == S_PRO_SWAP) | (state == S_P_SWAP);
  assign wf_start     = (state == S_P_WFGO);
  assign pass_start   = (state == S_P_START);
  assign first_pass   = (state == S_P_START) & is_first_pass;
  assign en           = (state == S_P_WFGO) | (state == S_P_WFW) | (state == S_P_WFDR);
  assign drain_go     = (state == S_DR_GO);
  assign wf_mode      = 1'b0;                          // WF_CONV (conv-only)
  assign cur_oct      = {3'b0, oct};
  assign busy         = (state != S_IDLE);
  assign done         = (state == S_DONE);

  // op / secondary fields are decoded but not consumed by the conv sequencer;
  // wide-temp upper bits are intentionally dropped via the slices above.
  // verilator lint_off UNUSED
  wire _unused_ok = &{1'b1, d_op, d_als, d_tc, d_flags,
                      d_ina, d_wa, d_outa,    // whole field (width-robust to EXT_AW=32)
                      d_ina2, d_ba, d_ra, d_dil, cin_c[12:9], cout_c[12:9],
                      wbwords[27:16], ictBand[32:IAW], octPtile[32:OBAW],
                      octdPt[32:0], octdHW[32:0], ictfHW[32:0],
                      octdExt[33:EXT_AW], octdSrc[33:OBAW],
                      bandExt[33:EXT_AW], bandDst[33:IAW],
                      fyWin[25:0], fyCols[27:0], oyWout[25:0], oyTw[25:0],
                      band_stride[23:LEN_W], plane_off[23:14], r0W[23:12],
                      Ptile[23:CW], glo_s[SW-1:14], ghi_s[SW-1:14],
                      gll_s[SW-1:14], glh_s[SW-1:14],
                      rs0[15:12], rse[15:12], cs0[15:12], cse[15:12],
                      load_hi[13:12], load_col_hi[13:12],
                      rows_loaded[13:COORD_W], cols_loaded[13:COORD_W],
                      top_pad[13:COORD_W], left_pad[13:COORD_W],
                      re_[11:0], ce_[11:0], dma_busy, dr_busy};
  // verilator lint_on UNUSED
endmodule
