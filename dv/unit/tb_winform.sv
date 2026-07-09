//============================================================================
// tb_winform.sv — drive the window former over four cases and check that the
// emitted activation-column stream is bit-exact vs argus.ops._im2col:
//   A  conv, symmetric pad=1, stride 1, 3x3  (both OOB directions)
//   B  conv, asymmetric SAME pad (0,1), stride 2, 3x3  (end-pad via the iy>=Hin
//      bound — the descriptor-v0.1 carry-forward)
//   P  maxpool windowing: same 3x3 stride-1 windows, INT8_MIN border sentinel
//   U  nearest-neighbour 2x upsample (mode WF_UP2, no pad)
// Channel SLICE is exercised by the ict=1 sweep (a non-zero ic_plane_base).
// Each case sweeps every (tap, ic_tile); per output position the 16-lane column
// is compared to the exported _im2col gather. Vectors: dv/export_vectors.py
// (wf_meta / wf_exp / wf_ibuf_{main,up}). Run from repo root.
//============================================================================
module tb_winform import argus_pkg::*; ();
  localparam int NL      = 16;
  localparam int IAW     = 12;
  localparam int COORD_W = 12;
  localparam int MAXPOS  = 256;
  localparam int RD_LAT  = 1;           // IBUF synchronous-read latency
  localparam int POSW    = $clog2(MAXPOS);
  localparam int MAXCASE = 8;
  localparam int METAW   = 17;          // fields per case in wf_meta
  localparam int MAXEXP  = 1 << 17;     // >= total exported column count
  localparam int LA      = ACT_W;       // module-local copy (iverilog: package params don't bind in tasks)

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  logic                     start, busy;
  logic                     mode;
  logic [3:0]               kh, kw, stride, dil;
  logic signed [COORD_W-1:0] pt, pl;
  logic [COORD_W-1:0]       Hin, Win, Hout, Wout;
  logic [IAW-1:0]           ic_plane_base;
  logic signed [ACT_W-1:0]  pad_value;
  logic [IAW-1:0]           ib_addr;
  logic [NL*ACT_W-1:0]      ib_rdata;
  logic                     col_valid, col_last;
  logic [POSW-1:0]          col_pos;
  logic [NL*ACT_W-1:0]      col_vec;

  winform #(.NLANES(NL), .IAW(IAW), .COORD_W(COORD_W), .MAXPOS(MAXPOS), .RD_LAT(RD_LAT)) dut (
    .clk(clk), .rst_n(rst_n), .start(start), .busy(busy),
    .mode(mode), .kh(kh), .kw(kw), .stride(stride), .dil(dil),
    .pt(pt), .pl(pl), .Hin(Hin), .Win(Win), .Hout(Hout), .Wout(Wout),
    .ic_plane_base(ic_plane_base), .pad_value(pad_value),
    .ib_addr(ib_addr), .ib_rdata(ib_rdata),
    .col_valid(col_valid), .col_pos(col_pos), .col_last(col_last), .col_vec(col_vec));

  // real synchronous-read IBUF (sram_sp): RD_LAT-cycle registered read, re tied
  // high (always-on macro). Loaded per case by hierarchical $readmemh(u_ib.mem).
  sram_sp #(.DW(NL*ACT_W), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(1'b0), .waddr({IAW{1'b0}}), .wdata({NL*ACT_W{1'b0}}),
    .re(1'b1), .raddr(ib_addr), .rdata(ib_rdata));

  logic [31:0] meta [0:1 + MAXCASE*METAW - 1];
  logic [31:0] expm [0:MAXEXP-1];
  int NCASE, errors, c, base;
  int mmode, mKH, mKW, mstr, mdil, mpt, mpl, mHin, mWin, mHout, mWout, mnct, mP, mpv, mplane, mibsel, mbase;

  task run_case;
    int tap, ict, p, lane, cyc, captured, idx;
    logic signed [LA-1:0] gv, ev;
    begin
      for (tap = 0; tap < mKH*mKW; tap = tap + 1)
        for (ict = 0; ict < mnct; ict = ict + 1) begin
          @(negedge clk);
          mode = mmode[0]; kh = (tap/mKW); kw = (tap%mKW);
          stride = mstr[3:0]; dil = mdil[3:0];
          pt = mpt[COORD_W-1:0]; pl = mpl[COORD_W-1:0];
          Hin = mHin[COORD_W-1:0]; Win = mWin[COORD_W-1:0];
          Hout = mHout[COORD_W-1:0]; Wout = mWout[COORD_W-1:0];
          ic_plane_base = (ict*mplane); pad_value = mpv[LA-1:0];
          start = 1; @(negedge clk); start = 0;
          captured = 0;
          for (cyc = 0; cyc < mP + 8; cyc = cyc + 1) begin
            if (col_valid) begin
              p = col_pos;
              if (p < mP)
                for (lane = 0; lane < NL; lane = lane + 1) begin
                  gv  = $signed(col_vec[lane*LA +: LA]);
                  idx = mbase + ((tap*mnct + ict)*mP + p)*NL + lane;
                  ev  = $signed(expm[idx][LA-1:0]);
                  if (gv !== ev) begin
                    errors = errors + 1;
                    if (errors <= 12)
                      $display("  WF c=%0d tap=%0d ict=%0d p=%0d lane=%0d got=%0d exp=%0d",
                               c, tap, ict, p, lane, gv, ev);
                  end
                end
              captured = captured + 1;
            end
            @(negedge clk);
          end
          if (captured != mP) begin
            errors = errors + 1;
            $display("  WF c=%0d tap=%0d ict=%0d cap %0d != %0d", c, tap, ict, captured, mP);
          end
        end
    end
  endtask

  initial begin
    errors = 0; start = 0; mode = 0; kh = 0; kw = 0; stride = 1; dil = 1;
    pt = 0; pl = 0; Hin = 0; Win = 0; Hout = 0; Wout = 0; ic_plane_base = 0; pad_value = 0;
    $readmemh("dv/unit/vectors/wf_meta.hex", meta);
    $readmemh("dv/unit/vectors/wf_exp.hex",  expm);
    NCASE = meta[0];

    rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1; @(negedge clk);

    for (c = 0; c < NCASE; c = c + 1) begin
      base = 1 + c*METAW;
      mmode = meta[base+0];  mKH = meta[base+1];  mKW = meta[base+2];  mstr = meta[base+3];
      mdil  = meta[base+4];  mpt = $signed(meta[base+5]);  mpl = $signed(meta[base+6]);
      mHin  = meta[base+7];  mWin = meta[base+8];  mHout = meta[base+9];  mWout = meta[base+10];
      mnct  = meta[base+11]; mP = meta[base+12]; mpv = $signed(meta[base+13]);
      mplane = meta[base+14]; mibsel = meta[base+15]; mbase = meta[base+16];
      if (mibsel == 0) $readmemh("dv/unit/vectors/wf_ibuf_main.hex", u_ib.mem);
      else             $readmemh("dv/unit/vectors/wf_ibuf_up.hex",   u_ib.mem);
      run_case;
    end

    if (errors == 0)
      $display("TB tb_winform: PASS (%0d cases: sym / asym-SAME / pool / up2 == _im2col)", NCASE);
    else
      $display("TB tb_winform: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
