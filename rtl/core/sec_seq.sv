//============================================================================
// sec_seq.sv — Phase-4 (+ W-axis tiling): the secondary-op sub-sequencer with
// FULL 2-D SPATIAL TILING for output footprints P = Hout*Wout > PMAX.
//
// The sec-op analogue of conv_seq. Given ONE descriptor whose `op` is a
// secondary op (MAXPOOL/UPSAMPLE/CONCAT/ELTADD) it derives the loop bounds and
// drives the SAME Phase-3 blocks (dma_fill, winform, sec_engine, out_stage,
// dma_drain). For P>PMAX it splits the output into a 2-D grid of tile_h x tile_w
// tiles and runs the proven single-tile sec schedule once per tile, so each tile
// processes th*tw <= PMAX positions:
//
//   for ti (r0 = ti*tile_h, th rows):
//     for tj (c0 = tj*tile_w, tw cols):
//       DMA-fill the 2-D input band into IBUF (one burst per channel-tile, both
//          inputs for elt/concat; when the band is narrower than the image it is
//          filled one row at a time) -- see HALO/edge math below.
//       for oct: run the op's winform/sec_engine schedule (Hin=rows_loaded,
//          Win=cols_loaded, Hout=th, Wout=tw, ic_plane_base=oct*band_stride,
//          out_base=oct*Ptile) -> OBUF[oct*Ptile..)
//       for oct: DMA-drain OBUF[oct*Ptile) -> out_addr + oct*(Hout*Wout)
//          + r0*Wout + c0  (one burst if full-width, else one per output row)
//
// sec_engine's `op` port is a private 2-bit SEC_* mode (NOT the 4-bit descriptor
// op_e), so this FSM MAPS the descriptor op:
//   OP_MAXPOOL(2)->SEC_POOL(0)  OP_UPSAMPLE(3)->SEC_UP2(1)
//   OP_CONCAT (4)->SEC_CONCAT(2) OP_ELTADD (5)->SEC_ELT(3)
//
// HALO/edge math per tile is symmetric in H and W (op-specialized via is_pool /
// is_up2 on the bounds; concat/elt use the identity stride=1,k=1,pad=0):
//   th = min(tile_h, Hout-r0)         tw = min(tile_w, Wout-c0)
//   POOL    : g_lo = r0*s - pad           gll = c0*s - pad
//             g_hi = (r0+th-1)*s+(k-1)-pad glh = (c0+tw-1)*s+(k-1)-pad
//   IDENTITY: g_lo = r0  g_hi = r0+th-1    gll = c0  glh = c0+tw-1
//   UP2     : g_lo = r0>>1 g_hi=(r0+th-1)>>1 gll = c0>>1 glh=(c0+tw-1)>>1
//   load_lo/hi = clamp [0,Hin-1]       load_col_lo/hi = clamp [0,Win-1]
//   rows_loaded,top_pad=load_lo-g_lo   cols_loaded,left_pad=load_col_lo-gll
// Feeding winform Hin=rows_loaded/Win=cols_loaded with pt/pl makes its OOB test
// fire EXACTLY at the true image edge (POOL only; UP2 forces oob=0, IDENTITY
// never pads). UP2 requires an EVEN tile_h AND tile_w so r0/c0 are even and the
// local iy=oy>>1/ix=ox>>1 map to the same input rows/cols as the global
// (r0+oy)>>1/(c0+ox)>>1 (the compiler's _tile_sbuf even=True + tile_w=128 when
// W-tiled both satisfy this).
//
// winform / sec_engine / sbuf / dma_fill / dma_drain / out_stage are UNCHANGED
// — this FSM only drives them. The W-untiled case (tile_w==0 or tile_w>=Wout)
// keeps tw=Wout, wtiled=0, and the fill/drain collapse to the single-burst H-tile
// path (band == full-width rows, one flat per-oc drain), so tb_seq_subgraph /
// tb_subgraph / tb_argus_* stay bit-identical.
//
// Per-tensor sec params (concat cc_*, eltwise ea_*) are supplied around the FSM
// (sec_in is exported so the param source can mux the two concat-input sets).
//============================================================================
module sec_seq
  import argus_pkg::*;
#(
  parameter int N       = ARRAY_N,
  parameter int PMAX    = 128,
  parameter int IAW     = 12,            // IBUF / winform address width
  parameter int COORD_W = 12,            // winform coordinate width
  parameter int EXT_AW  = 16,            // memory-port (external) address width
  parameter int LEN_W   = 16,            // DMA burst length width
  parameter int OBAW    = 10,            // OBUF address width
  parameter int REC_BITS= 384
)(
  input  logic                    clk,
  input  logic                    rst_n,
  // ---- command ----
  input  logic                    start,
  input  logic [REC_BITS-1:0]     rec,
  output logic                    busy,
  output logic                    done,
  // ---- DMA fill (IBUF only) ----
  output logic                    dma_start,
  input  logic                    dma_busy,
  input  logic                    dma_done,
  output logic [EXT_AW-1:0]       dma_ext_base,
  output logic [IAW-1:0]          dma_dst_base,
  output logic [LEN_W-1:0]        dma_len,
  output logic                    fill_wb,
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
  output logic [IAW-1:0]          wf_icpb,
  output logic signed [ACT_W-1:0] wf_pad_value,
  // ---- sec_engine control ----
  output logic [1:0]              se_op,        // SEC_* (mapped from descriptor op)
  output logic                    se_load,
  output logic                    se_first,
  output logic                    se_drain_go,
  output logic [$clog2(PMAX+1)-1:0] se_n_pos,
  output logic [OBAW-1:0]         out_base,
  output logic                    sec_in,       // concat: 1 while on input B
  // ---- DMA drain (OBUF -> external) ----
  output logic                    dr_start,
  input  logic                    dr_busy,
  input  logic                    dr_done,
  output logic [EXT_AW-1:0]       dr_ext_base,
  output logic [OBAW-1:0]         dr_src_base,
  output logic [LEN_W-1:0]        dr_len
);
  localparam int CW = $clog2(PMAX+1);
  localparam int SW = 24;                          // signed tile-geometry width
  localparam logic [3:0] OPC_MAXPOOL=4'd2, OPC_UPSAMPLE=4'd3, OPC_CONCAT=4'd4, OPC_ELTADD=4'd5;
  localparam logic [1:0] SEC_POOL=2'd0, SEC_UP2=2'd1, SEC_CONCAT=2'd2, SEC_ELT=2'd3;
  localparam logic signed [ACT_W-1:0] INT8_MIN = {1'b1, {(ACT_W-1){1'b0}}};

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
  // Op class + layer-constant bounds (registered at `start`).
  // ------------------------------------------------------------------------
  logic         is_pool, is_up2, is_concat, is_elt;
  logic [8:0]   nct, nctm1;       // ceil(cin/16), nct-1
  logic [9:0]   octcnt, octcntm1; // outer count (2*nct for concat)
  logic [3:0]   kmax;             // pool (k-1) ; 0 for non-pool
  logic [3:0]   stride_r;         // pool stride ; 1 for non-pool
  logic [1:0]   pad_r;            // pool pad ; 0 for non-pool
  logic [23:0]  hw, P;            // Hin*Win (input plane), Hout*Wout (output plane)
  logic [11:0]  Hin_r, Win_r, Hout_r, Wout_r;
  logic [11:0]  th_eff;           // effective tile height (== Hout when untiled)
  logic [11:0]  tw_eff;           // effective tile width  (== Wout when untiled)

  wire [12:0] cin_c = ({1'b0, d_cin} + 13'd15) >> 4;
  wire        h_untiled = (d_th == 8'd0) || ({4'b0, d_th} >= d_hout);
  wire        w_untiled = (d_tw == 8'd0) || ({4'b0, d_tw} >= d_wout);
  wire [11:0] th_eff_w  = h_untiled ? d_hout : {4'b0, d_th};
  wire [11:0] tw_eff_w  = w_untiled ? d_wout : {4'b0, d_tw};

  // ------------------------------------------------------------------------
  // Per-tile geometry state (H = rows, W = cols).
  // ------------------------------------------------------------------------
  logic [11:0]  r0, c0, th, tw, re_, ce_;
  logic         last_htile, last_wtile;
  logic [15:0]  rs0, rse, cs0, cse;        // r0*s, re_*s, c0*s, ce_*s (pool)
  logic [11:0]  r0h, reh, c0h, ceh;        // r0>>1, re_>>1, c0>>1, ce_>>1 (up2)
  logic signed [SW-1:0] glo_s, ghi_s, gll_s, glh_s;
  logic [13:0]  load_lo, load_hi, rows_loaded, top_pad;
  logic [13:0]  load_col_lo, load_col_hi, cols_loaded, left_pad;
  logic [23:0]  band_stride;      // rows_loaded*cols_loaded (IBUF plane stride/len)
  logic [23:0]  plane_off;        // load_lo*Win + load_col_lo (band TL in the plane)
  logic [23:0]  r0W;              // r0*Wout (ext row offset into the output plane)
  logic [23:0]  Ptile;           // th*tw (positions this tile, <= PMAX)
  logic         wtiled;           // this tile is narrower than full image width

  // ------------------------------------------------------------------------
  // Inner loop state.
  // ------------------------------------------------------------------------
  logic [9:0]   oct;              // compute outer index
  logic [9:0]   octd;             // drain oc_tile index
  logic [8:0]   ictf;             // band-fill channel-tile index
  logic [3:0]   pkh, pkw;         // pool window taps
  logic [13:0]  fy;               // band-fill row counter
  logic [13:0]  oy_d;             // output-drain row counter
  logic [15:0]  wcnt;             // generic wait down-counter

  wire last_oct   = (oct  == octcntm1);
  wire last_octd  = (octd == octcntm1);
  wire pool_first = (pkh == 4'd0) & (pkw == 4'd0);
  wire pool_last  = (pkh == kmax) & (pkw == kmax);
  wire cc_in_b    = (oct >= {1'b0, nct});
  wire [13:0] th14 = {2'b0, th};
  wire last_fill_row = ~wtiled | (fy   == (rows_loaded - 14'd1));
  wire last_drn_row  = ~wtiled | (oy_d == (th14        - 14'd1));

  // combinational products (narrowed via explicit slices)
  wire [33:0] octBSw  = oct  * band_stride;          // ic_plane_base this oct
  wire [33:0] octPt   = oct  * Ptile;                // OBUF base for this oc_tile
  wire [33:0] octdPt  = octd * Ptile;                // OBUF drain source base
  wire [33:0] octdP   = octd * P;                    // oc_tile output-plane offset
  wire [32:0] nctBSw  = nct  * band_stride;          // nct*band_stride
  wire [35:0] eltB_ic = {2'd0, nctBSw} + {2'd0, octBSw};        // elt B icpb
  wire [32:0] ictfHW  = ictf * hw;                   // ch-tile input-plane offset
  wire [32:0] ictfBS  = ictf * band_stride;          // ch-tile IBUF band offset
  // band fill: ext = in[2] + ictf*hw + plane_off + fy*Win ; dst = (B? nctBS:0) + ictf*bs + fy*cols
  wire [25:0] fyWin   = fy * Win_r;
  wire [27:0] fyCols  = fy * cols_loaded;
  wire [33:0] bandExtA= {2'b0, d_ina}  + {1'b0, ictfHW} + {10'b0, plane_off} + {8'b0, fyWin};
  wire [33:0] bandExtB= {2'b0, d_ina2} + {1'b0, ictfHW} + {10'b0, plane_off} + {8'b0, fyWin};
  wire [33:0] bandDstA= {1'b0, ictfBS} + {6'b0, fyCols};
  wire [33:0] bandDstB= {1'b0, nctBSw} + {1'b0, ictfBS} + {6'b0, fyCols};
  // drain: ext = out_addr + octd*P + r0W + c0 + oy_d*Wout ; src = octd*Ptile + oy_d*tw
  wire [25:0] oyWout  = oy_d * Wout_r;
  wire [25:0] oyTw    = oy_d * tw;
  wire [34:0] octdExt = {3'b0, d_outa} + {1'b0, octdP} + {11'b0, r0W}
                         + {23'b0, c0} + {9'b0, oyWout};
  wire [33:0] octdSrc = octdPt + {8'b0, oyTw};

  // ------------------------------------------------------------------------
  // FSM.
  // ------------------------------------------------------------------------
  localparam logic [5:0]
    S_IDLE=6'd0,  S_DRV1=6'd1,  S_DRV2=6'd2,  S_DRV3=6'd3,
    S_TD1=6'd4,   S_TD2=6'd5,   S_TD3=6'd6,   S_TD4=6'd7,  S_TD5=6'd8,
    S_TD6=6'd9,   S_TD7=6'd10,
    S_FA_SET=6'd11, S_FA_GO=6'd12, S_FA_W=6'd13, S_FA_NX=6'd14,
    S_FB_SET=6'd15, S_FB_GO=6'd16, S_FB_W=6'd17, S_FB_NX=6'd18,
    S_PL_SET=6'd19, S_PL_GO=6'd20, S_PL_W=6'd21, S_PL_ST=6'd22, S_PL_PNX=6'd23,
    S_PL_DRGO=6'd24, S_PL_DRW=6'd25, S_PL_ONX=6'd26,
    S_U2_SET=6'd27, S_U2_GO=6'd28, S_U2_W=6'd29, S_U2_ST=6'd30, S_U2_ONX=6'd31,
    S_EL_AS=6'd32, S_EL_AGO=6'd33, S_EL_AW=6'd34, S_EL_AST=6'd35,
    S_EL_BS=6'd36, S_EL_BGO=6'd37, S_EL_BW=6'd38, S_EL_BST=6'd39, S_EL_ONX=6'd40,
    S_CC_SET=6'd41, S_CC_GO=6'd42, S_CC_W=6'd43, S_CC_ST=6'd44, S_CC_NX=6'd45,
    S_OUT_SET=6'd46, S_OUT_GO=6'd47, S_OUT_W=6'd48, S_OUT_NX=6'd49,
    S_TILE_NX=6'd50, S_DONE=6'd51;

  logic [5:0] state;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE;
      is_pool<=1'b0; is_up2<=1'b0; is_concat<=1'b0; is_elt<=1'b0;
      nct<='0; nctm1<='0; octcnt<='0; octcntm1<='0; kmax<='0; stride_r<='0; pad_r<='0;
      hw<='0; P<='0; Hin_r<='0; Win_r<='0; Hout_r<='0; Wout_r<='0; th_eff<='0; tw_eff<='0;
      r0<='0; c0<='0; th<='0; tw<='0; re_<='0; ce_<='0; last_htile<=1'b0; last_wtile<=1'b0;
      rs0<='0; rse<='0; cs0<='0; cse<='0; r0h<='0; reh<='0; c0h<='0; ceh<='0;
      glo_s<='0; ghi_s<='0; gll_s<='0; glh_s<='0;
      load_lo<='0; load_hi<='0; rows_loaded<='0; top_pad<='0;
      load_col_lo<='0; load_col_hi<='0; cols_loaded<='0; left_pad<='0;
      band_stride<='0; plane_off<='0; r0W<='0; Ptile<='0; wtiled<=1'b0;
      oct<='0; octd<='0; ictf<='0; pkh<='0; pkw<='0; fy<='0; oy_d<='0; wcnt<='0;
      dma_ext_base<='0; dma_dst_base<='0; dma_len<='0;
      wf_mode<=1'b0; wf_kh<='0; wf_kw<='0; wf_stride<='0; wf_dil<='0;
      wf_pt<='0; wf_pl<='0; wf_Hin<='0; wf_Win<='0; wf_Hout<='0; wf_Wout<='0;
      wf_icpb<='0; wf_pad_value<='0;
      se_op<='0; se_load<=1'b0; se_first<=1'b0; se_n_pos<='0;
      out_base<='0; sec_in<=1'b0;
      dr_ext_base<='0; dr_src_base<='0; dr_len<='0;
    end else begin
      case (state)
        // ---- accept a command, derive layer constants ----
        S_IDLE: if (start) begin
          is_pool   <= (d_op == OPC_MAXPOOL);
          is_up2    <= (d_op == OPC_UPSAMPLE);
          is_concat <= (d_op == OPC_CONCAT);
          is_elt    <= (d_op == OPC_ELTADD);
          nct      <= cin_c[8:0];
          hw       <= d_hin * d_win;
          P        <= d_hout * d_wout;
          kmax     <= (d_op == OPC_MAXPOOL) ? ({1'b0, d_k} - 4'd1) : 4'd0;
          stride_r <= (d_op == OPC_MAXPOOL) ? {2'b0, d_stride} : 4'd1;
          pad_r    <= (d_op == OPC_MAXPOOL) ? d_pad : 2'd0;
          Hin_r    <= d_hin;  Win_r <= d_win;  Hout_r <= d_hout;  Wout_r <= d_wout;
          th_eff   <= th_eff_w;
          tw_eff   <= tw_eff_w;
          state <= S_DRV1;
        end
        S_DRV1: begin
          octcnt <= is_concat ? {nct, 1'b0} : {1'b0, nct};
          nctm1  <= nct - 9'd1;
          state  <= S_DRV2;
        end
        S_DRV2: begin
          octcntm1 <= octcnt - 10'd1;
          state    <= S_DRV3;
        end
        S_DRV3: begin
          // layer-constant winform geometry + sec_engine op (per-tile geom in S_TD*)
          wf_mode      <= is_up2;
          wf_stride    <= stride_r;
          wf_dil       <= 4'd1;
          wf_kh        <= '0;
          wf_kw        <= '0;
          wf_pad_value <= is_pool ? INT8_MIN : '0;
          se_op        <= is_pool   ? SEC_POOL :
                          is_up2    ? SEC_UP2  :
                          is_concat ? SEC_CONCAT : SEC_ELT;
          r0    <= '0;  c0 <= '0;
          state <= S_TD1;
        end

        // ---- per-tile geometry derive (H + W, symmetric, op-specialized) ----
        S_TD1: begin
          th         <= (th_eff < (Hout_r - r0)) ? th_eff : (Hout_r - r0);
          last_htile <= (th_eff >= (Hout_r - r0));
          rs0        <= r0 * stride_r;                 // pool: r0*stride
          r0h        <= r0 >> 1;                       // up2 : r0>>1
          r0W        <= r0 * Wout_r;
          tw         <= (tw_eff < (Wout_r - c0)) ? tw_eff : (Wout_r - c0);
          last_wtile <= (tw_eff >= (Wout_r - c0));
          cs0        <= c0 * stride_r;
          c0h        <= c0 >> 1;
          state      <= S_TD2;
        end
        S_TD2: begin
          re_   <= r0 + th - 12'd1;
          ce_   <= c0 + tw - 12'd1;
          Ptile <= th * tw;
          wtiled<= (tw != Wout_r);
          glo_s <= is_up2 ? $signed({{(SW-12){1'b0}}, r0h})
                          : ($signed({{(SW-16){1'b0}}, rs0}) - $signed({{(SW-2){1'b0}}, pad_r}));
          gll_s <= is_up2 ? $signed({{(SW-12){1'b0}}, c0h})
                          : ($signed({{(SW-16){1'b0}}, cs0}) - $signed({{(SW-2){1'b0}}, pad_r}));
          state <= S_TD3;
        end
        S_TD3: begin
          rse         <= re_ * stride_r;
          reh         <= re_ >> 1;
          cse         <= ce_ * stride_r;
          ceh         <= ce_ >> 1;
          load_lo     <= glo_s[SW-1] ? 14'd0 : glo_s[13:0];
          top_pad     <= glo_s[SW-1] ? (-glo_s[13:0]) : 14'd0;
          load_col_lo <= gll_s[SW-1] ? 14'd0 : gll_s[13:0];
          left_pad    <= gll_s[SW-1] ? (-gll_s[13:0]) : 14'd0;
          state       <= S_TD4;
        end
        S_TD4: begin
          ghi_s <= is_up2 ? $signed({{(SW-12){1'b0}}, reh})
                          : ($signed({{(SW-16){1'b0}}, rse}) + $signed({{(SW-4){1'b0}}, kmax})
                             - $signed({{(SW-2){1'b0}}, pad_r}));
          glh_s <= is_up2 ? $signed({{(SW-12){1'b0}}, ceh})
                          : ($signed({{(SW-16){1'b0}}, cse}) + $signed({{(SW-4){1'b0}}, kmax})
                             - $signed({{(SW-2){1'b0}}, pad_r}));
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
          se_n_pos <= Ptile[CW-1:0];
          ictf     <= '0;
          fy       <= '0;
          state    <= S_FA_SET;
        end

        // ---- DMA-fill input A's band (one burst per channel-tile, or per band
        //      row when the tile is narrower than full image width) ----
        S_FA_SET: begin
          dma_ext_base <= bandExtA[EXT_AW-1:0];
          dma_dst_base <= bandDstA[IAW-1:0];
          dma_len      <= wtiled ? {{(LEN_W-14){1'b0}}, cols_loaded}
                                 : band_stride[LEN_W-1:0];
          state        <= S_FA_GO;
        end
        S_FA_GO: state <= S_FA_W;
        S_FA_W:  if (dma_done) state <= S_FA_NX;
        S_FA_NX: if (!last_fill_row) begin fy <= fy + 14'd1; state <= S_FA_SET; end
                 else begin
                   fy <= '0;
                   if (ictf == nctm1) begin
                     if (is_elt | is_concat) begin ictf <= '0; state <= S_FB_SET; end
                     else begin
                       oct<='0; pkh<='0; pkw<='0;
                       state <= is_pool ? S_PL_SET : S_U2_SET;
                     end
                   end else begin ictf <= ictf + 9'd1; state <= S_FA_SET; end
                 end

        // ---- DMA-fill input B's band (elt / concat) ----
        S_FB_SET: begin
          dma_ext_base <= bandExtB[EXT_AW-1:0];
          dma_dst_base <= bandDstB[IAW-1:0];
          dma_len      <= wtiled ? {{(LEN_W-14){1'b0}}, cols_loaded}
                                 : band_stride[LEN_W-1:0];
          state        <= S_FB_GO;
        end
        S_FB_GO: state <= S_FB_W;
        S_FB_W:  if (dma_done) state <= S_FB_NX;
        S_FB_NX: if (!last_fill_row) begin fy <= fy + 14'd1; state <= S_FB_SET; end
                 else begin
                   fy <= '0;
                   if (ictf == nctm1) begin
                     oct<='0;
                     state <= is_elt ? S_EL_AS : S_CC_SET;
                   end else begin ictf <= ictf + 9'd1; state <= S_FB_SET; end
                 end

        // ================= POOL =================
        S_PL_SET: begin
          se_load <= 1'b1; se_first <= pool_first;
          wf_kh   <= pkh;  wf_kw    <= pkw;
          wf_icpb <= octBSw[IAW-1:0];
          state   <= S_PL_GO;
        end
        S_PL_GO: state <= S_PL_W;
        S_PL_W:  if (!wf_busy) state <= S_PL_ST;
        S_PL_ST: state <= S_PL_PNX;
        S_PL_PNX: begin
          if (!pool_last) begin
            if (pkw != kmax) pkw <= pkw + 4'd1;
            else begin pkw <= '0; pkh <= pkh + 4'd1; end
            state <= S_PL_SET;
          end else begin
            se_load  <= 1'b0;
            out_base <= octPt[OBAW-1:0];
            state    <= S_PL_DRGO;
          end
        end
        S_PL_DRGO: begin wcnt <= Ptile[15:0] + 16'd7; state <= S_PL_DRW; end
        S_PL_DRW:  if (wcnt == 16'd0) state <= S_PL_ONX;
                   else wcnt <= wcnt - 16'd1;
        S_PL_ONX: begin
          if (last_oct) begin octd <= '0; oy_d <= '0; state <= S_OUT_SET; end
          else begin oct <= oct + 10'd1; pkh<='0; pkw<='0; state <= S_PL_SET; end
        end

        // ================= UP2 =================
        S_U2_SET: begin
          se_load  <= 1'b0;
          wf_icpb  <= octBSw[IAW-1:0];
          out_base <= octPt[OBAW-1:0];
          state    <= S_U2_GO;
        end
        S_U2_GO: state <= S_U2_W;
        S_U2_W:  if (!wf_busy) state <= S_U2_ST;
        S_U2_ST: state <= S_U2_ONX;
        S_U2_ONX: begin
          if (last_oct) begin octd <= '0; oy_d <= '0; state <= S_OUT_SET; end
          else begin oct <= oct + 10'd1; state <= S_U2_SET; end
        end

        // ================= ELT =================
        S_EL_AS: begin                       // sweep 1: load operand A
          se_load <= 1'b1; se_first <= 1'b0;
          wf_icpb <= octBSw[IAW-1:0];
          state   <= S_EL_AGO;
        end
        S_EL_AGO: state <= S_EL_AW;
        S_EL_AW:  if (!wf_busy) state <= S_EL_AST;
        S_EL_AST: state <= S_EL_BS;
        S_EL_BS: begin                       // sweep 2: stream operand B + drain
          se_load  <= 1'b0;
          wf_icpb  <= eltB_ic[IAW-1:0];
          out_base <= octPt[OBAW-1:0];
          state    <= S_EL_BGO;
        end
        S_EL_BGO: state <= S_EL_BW;
        S_EL_BW:  if (!wf_busy) state <= S_EL_BST;
        S_EL_BST: state <= S_EL_ONX;
        S_EL_ONX: begin
          if (last_oct) begin octd <= '0; oy_d <= '0; state <= S_OUT_SET; end
          else begin oct <= oct + 10'd1; state <= S_EL_AS; end
        end

        // ================= CONCAT =================
        S_CC_SET: begin
          se_load  <= 1'b0;
          wf_icpb  <= octBSw[IAW-1:0];
          out_base <= octPt[OBAW-1:0];
          sec_in   <= cc_in_b;
          state    <= S_CC_GO;
        end
        S_CC_GO: state <= S_CC_W;
        S_CC_W:  if (!wf_busy) state <= S_CC_ST;
        S_CC_ST: state <= S_CC_NX;
        S_CC_NX: begin
          if (last_oct) begin octd <= '0; oy_d <= '0; state <= S_OUT_SET; end
          else begin oct <= oct + 10'd1; state <= S_CC_SET; end
        end

        // ---- DMA-drain each oc_tile to its strided slot (one burst if full
        //      width, else one burst per output row) ----
        S_OUT_SET: begin
          dr_src_base <= octdSrc[OBAW-1:0];
          dr_ext_base <= octdExt[EXT_AW-1:0];
          dr_len      <= wtiled ? {{(LEN_W-12){1'b0}}, tw} : Ptile[LEN_W-1:0];
          state       <= S_OUT_GO;
        end
        S_OUT_GO: state <= S_OUT_W;
        S_OUT_W:  if (dr_done) state <= S_OUT_NX;
        S_OUT_NX: if (!last_drn_row) begin oy_d <= oy_d + 14'd1; state <= S_OUT_SET; end
                  else begin
                    oy_d <= '0;
                    if (last_octd) state <= S_TILE_NX;
                    else begin octd <= octd + 10'd1; state <= S_OUT_SET; end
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
  // Moore-decoded strobe / constant outputs.
  // ------------------------------------------------------------------------
  assign dma_start   = (state == S_FA_GO) | (state == S_FB_GO);
  assign wf_start    = (state == S_PL_GO) | (state == S_U2_GO) |
                       (state == S_EL_AGO)| (state == S_EL_BGO)| (state == S_CC_GO);
  assign se_drain_go = (state == S_PL_DRGO);
  assign dr_start    = (state == S_OUT_GO);
  assign fill_wb     = 1'b0;           // sec ops fill IBUF only
  assign busy        = (state != S_IDLE);
  assign done        = (state == S_DONE);

  // unused descriptor fields / product high bits (decoded but not consumed here)
  // verilator lint_off UNUSED
  wire _unused_ok = &{1'b1, d_cout, d_dil, d_als, d_tc, d_flags,
                      d_wa, d_ba, d_ra,
                      d_ina, d_ina2, d_outa,    // whole field (width-robust to EXT_AW=32)
                      cin_c[12:9],
                      octBSw[33:IAW], octPt[33:OBAW], octdPt[33:OBAW], octdP[33:0],
                      nctBSw[32:0], eltB_ic[35:IAW], ictfHW[32:0], ictfBS[32:IAW],
                      bandExtA[33:EXT_AW], bandExtB[33:EXT_AW],
                      bandDstA[33:IAW], bandDstB[33:IAW],
                      octdExt[34:EXT_AW], octdSrc[33:OBAW],
                      fyWin[25:0], fyCols[27:0], oyWout[25:0], oyTw[25:0],
                      band_stride[23:LEN_W], plane_off[23:14],
                      r0W[23:12], Ptile[23:CW], P[23:0], glo_s[SW-1:14], ghi_s[SW-1:14],
                      gll_s[SW-1:14], glh_s[SW-1:14],
                      rs0[15:12], rse[15:12], cs0[15:12], cse[15:12],
                      r0h[11:0], reh[11:0], c0h[11:0], ceh[11:0],
                      load_hi[13:12], load_col_hi[13:12],
                      rows_loaded[13:COORD_W], cols_loaded[13:COORD_W],
                      top_pad[13:COORD_W], left_pad[13:COORD_W],
                      re_[11:0], ce_[11:0], dma_busy, dr_busy};
  // verilator lint_on UNUSED
endmodule
