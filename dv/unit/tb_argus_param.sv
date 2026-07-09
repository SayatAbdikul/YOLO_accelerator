//============================================================================
// tb_argus_param.sv — Phase-4 step 4.6: the WHOLE accelerator, end to end, with
// the HARDWARE PARAM STORE. This is tb_argus_e2e with the LAST harness crutch
// removed: the quant/sec sideband (per-oc requant, z_out, za, activation LUT,
// concat/eltwise rescale) is NO LONGER driven by the testbench. Instead every
// parameter is packed into the off-chip device memory as a per-layer PARAM BLOCK
// (the FROZEN doc-09 §14 layout) and FETCHED by the chip over the io_link, keyed
// on the descriptor's req_addr / lut_addr — exactly as the real chip will.
//
//   * descriptor stream + input image + packed weights + PARAM BLOCKS + the
//     activation LUT all live in the off-chip device (io_link_dev);
//   * "firmware" writes DESC_BASE/DESC_COUNT and pulses CTRL.GO;
//   * argus_core_pp loads the descriptors, and for each layer fetches its param
//     block (param_loader -> param_ram) and, for conv, its LUT (lut_loader ->
//     act_lut), then runs the datapath — all over the one narrow link;
//   * firmware polls STATUS until DONE & link idle, then we check every drained
//     region in device memory bit-exact vs the same numpy oracle.
//
// Same 6-layer subgraph and SAME golden vectors as tb_argus_e2e; the only change
// is WHERE the params come from. PASS == every layer bit-exact, with ZERO
// harness-driven sideband. Run from repo root.
//============================================================================
module tb_argus_param import argus_pkg::*; ();
  localparam int N    = 16;
  localparam int K    = 16;
  localparam int PMAX = 128;
  localparam int AW   = $clog2(PMAX);
  localparam int CW   = $clog2(PMAX+1);
  localparam int MAXOC= 64;
  localparam int MAXG = 64;
  localparam int IAW    = 12;
  localparam int COORD_W= 12;
  localparam int MAXPOS = 256;
  localparam int RD_LAT = 1;
  localparam int EXT_AW = 16;
  localparam int LEN_W  = 16;
  localparam int FLIT_W = 16;
  localparam int DWW    = N*ACT_W;            // 128
  localparam int WB_AW  = 11;
  localparam int OBAW   = 10;
  localparam int NWORDS = (N*K*W_W)/DWW;      // words per weight tile (16)
  localparam int REC_BITS = 384;
  localparam int IDXW   = 8;
  localparam int NDESC  = 16;
  localparam int NW     = REC_BITS/DWW;       // 3
  localparam int DEPTH  = 4096;
  localparam int ACTW  = ACT_W;
  localparam int BIASW = BIAS_W;
  localparam int MANTW = MANT_W;
  localparam int NWp   = N_W;

  // disjoint device-memory regions (== tb_argus_e2e) + descriptor stream
  localparam int IN0 = 0;
  localparam int WB1 = 64;
  localparam int WB3 = 352;
  localparam int R1  = 640;
  localparam int R2  = 768;
  localparam int R3  = 800;
  localparam int R4  = 816;
  localparam int R5  = 880;
  localparam int R6  = 944;
  localparam int DBASE = 1200;                // descriptor stream base
  localparam int NREC  = 6;
  // ---- param-store regions (DW-word addresses; the chip fetches these) ----
  localparam int LUTB = 1300;                 // shared LeakyReLU table (16 words)
  localparam int PB1  = 1320;                 // L1 conv param block
  localparam int PB3  = 1550;                 // L3 conv param block
  localparam int PB5  = 1750;                 // L5 eltwise param block (3 words)
  localparam int PB6  = 1760;                 // L6 concat  param block (2 words)

  localparam [31:0] R_CTRL=32'h00, R_STAT=32'h04, R_BASE=32'h08, R_CNT=32'h0C;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n;

  // ---- firmware native bus ----
  logic        mem_valid;
  logic [31:0] mem_addr, mem_wdata;
  logic [3:0]  mem_wstrb;
  logic        mem_ready;
  logic [31:0] mem_rdata;

  // ---- narrow link (core <-> device) ----
  logic              o_valid, i_ready, i_valid, o_ready;
  logic [FLIT_W-1:0] o_data, i_data;

  // ---- DUT debug selects (observability only — NO sideband driven) ----
  wire [IDXW-1:0] desc_idx;
  wire [11:0]     cur_oct;
  wire            sec_in, use_sec, busy, done;

  // ======== DUT: the autonomous param-store core ========
  argus_core_pp #(.N(N), .K(K), .PMAX(PMAX), .IAW(IAW), .COORD_W(COORD_W),
               .EXT_AW(EXT_AW), .LEN_W(LEN_W), .WB_AW(WB_AW), .OBAW(OBAW),
               .REC_BITS(REC_BITS), .IDXW(IDXW), .FLIT_W(FLIT_W),
               .MAXPOS(MAXPOS), .RD_LAT(RD_LAT), .NDESC(NDESC)) u_core (
    .clk(clk), .rst_n(rst_n),
    .mem_valid(mem_valid), .mem_addr(mem_addr), .mem_wdata(mem_wdata),
    .mem_wstrb(mem_wstrb), .mem_ready(mem_ready), .mem_rdata(mem_rdata),
    .o_valid(o_valid), .o_data(o_data), .i_ready(i_ready),
    .i_valid(i_valid), .i_data(i_data), .o_ready(o_ready),
    .desc_idx(desc_idx), .cur_oct(cur_oct), .sec_in(sec_in), .use_sec(use_sec),
    .busy(busy), .done(done));

  // ======== off-chip device (PSRAM behind FPGA/MCU) ========
  io_link_dev #(.DW(DWW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .FLIT_W(FLIT_W), .DEPTH(DEPTH)) u_dev (
    .clk(clk), .rst_n(rst_n),
    .d_valid(o_valid), .d_data(o_data), .d_ready(i_ready),
    .u_valid(i_valid), .u_data(i_data), .u_ready(o_ready));

  // ======== golden vectors (same set as tb_argus_e2e) ========
  logic [31:0] l1c[0:15], l3c[0:15];
  logic [31:0] l1w[0:MAXG*N*K-1], l3w[0:MAXG*N*K-1];
  logic [31:0] l1bias[0:MAXOC-1], l1mant[0:MAXOC-1], l1n[0:MAXOC-1], l1zout[0:0];
  logic [31:0] l3bias[0:MAXOC-1], l3mant[0:MAXOC-1], l3n[0:MAXOC-1], l3zout[0:0];
  logic [31:0] l2c[0:15], l4c[0:15], l5c[0:15], l6c[0:15], l5p[0:15], l6p[0:15];
  logic [31:0] cy[0:4095];
  logic [31:0] lutv[0:255];

  integer errors, oct, p, k, j, g, ng, ii, timeout;
  integer po, pw, nocta;
  logic [DWW-1:0] wword, got_word, exp_word;
  logic [31:0] rd;
  logic [REC_BITS-1:0] drecs [0:NREC-1];

  // ---- descriptor packer (LSB-first; now carries req_addr + lut_addr) ----
  task pack_desc(
    output reg [REC_BITS-1:0] r,
    input integer op, cin, cout, hin, win, hout, wout,
    input integer kk, strd, pd, als, flg,
    input integer ina, ina2, wa, outa, ra, la);
    begin
      r = '0;
      r[0   +: 4]  = op[3:0];
      r[4   +: 12] = cin[11:0];
      r[16  +: 12] = cout[11:0];
      r[28  +: 12] = hin[11:0];
      r[40  +: 12] = win[11:0];
      r[52  +: 12] = hout[11:0];
      r[64  +: 12] = wout[11:0];
      r[76  +: 3]  = kk[2:0];
      r[79  +: 2]  = strd[1:0];
      r[81  +: 2]  = pd[1:0];
      r[83  +: 2]  = 2'd1;            // dilation
      r[85  +: 2]  = als[1:0];
      r[111 +: 8]  = flg[7:0];
      r[119 +: 32] = ina[31:0];
      r[151 +: 32] = ina2[31:0];
      r[183 +: 32] = wa[31:0];
      r[215 +: 32] = outa[31:0];
      r[279 +: 32] = ra[31:0];        // req_addr -> param block base
      r[311 +: 32] = la[31:0];        // lut_addr -> activation table base
    end
  endtask

  // ---- write one i32 word into a DW-packed device-memory block ----
  task automatic xw32(input integer wbase, input integer idx, input [31:0] val);
    reg [DWW-1:0] tmp;
    begin
      tmp = u_dev.xmem[wbase + idx/4];
      tmp[(idx%4)*32 +: 32] = val;
      u_dev.xmem[wbase + idx/4] = tmp;
    end
  endtask

  // ---- firmware bus master ----
  task automatic bwrite(input [31:0] a, input [31:0] d);
    begin
      @(negedge clk); mem_addr=a; mem_wdata=d; mem_wstrb=4'hF; mem_valid=1;
      @(negedge clk); mem_valid=0; mem_wstrb=0; mem_addr=0; mem_wdata=0;
    end
  endtask
  task automatic bread(input [31:0] a, output [31:0] d);
    begin
      @(negedge clk); mem_addr=a; mem_wstrb=0; mem_valid=1;
      @(negedge clk); d=mem_rdata; mem_valid=0; mem_addr=0;
    end
  endtask

  // ---- check a drained [noct,Pv,16] region in DEVICE memory vs cy[c*Pv+p] ----
  task automatic check_region(input int outx, input int noct, input int Pv, input string tag);
    begin
      for (oct=0; oct<noct; oct=oct+1)
        for (p=0; p<Pv; p=p+1) begin
          exp_word='0;
          for (j=0; j<N; j=j+1)
            exp_word[j*ACTW +: ACTW] = cy[(oct*16 + j)*Pv + p][ACTW-1:0];
          got_word = u_dev.xmem[outx + oct*Pv + p];
          if (got_word !== exp_word) begin
            errors=errors+1;
            if (errors<=12) $display("  %s oct=%0d p=%0d got=%h exp=%h", tag, oct, p, got_word, exp_word);
          end
        end
    end
  endtask

  initial begin
    errors=0;
    mem_valid=0; mem_addr=0; mem_wdata=0; mem_wstrb=0;

    // ---- load golden vectors ----
    $readmemh("dv/unit/vectors/sg_l1_counts.hex", l1c);
    $readmemh("dv/unit/vectors/sg_l1_w.hex",   l1w);
    $readmemh("dv/unit/vectors/sg_l1_bias.hex",l1bias);
    $readmemh("dv/unit/vectors/sg_l1_mant.hex",l1mant);
    $readmemh("dv/unit/vectors/sg_l1_n.hex",   l1n);
    $readmemh("dv/unit/vectors/sg_l1_zout.hex",l1zout);
    $readmemh("dv/unit/vectors/sg_l3_counts.hex", l3c);
    $readmemh("dv/unit/vectors/sg_l3_w.hex",   l3w);
    $readmemh("dv/unit/vectors/sg_l3_bias.hex",l3bias);
    $readmemh("dv/unit/vectors/sg_l3_mant.hex",l3mant);
    $readmemh("dv/unit/vectors/sg_l3_n.hex",   l3n);
    $readmemh("dv/unit/vectors/sg_l3_zout.hex",l3zout);
    $readmemh("dv/unit/vectors/sg_l2_counts.hex", l2c);
    $readmemh("dv/unit/vectors/sg_l4_counts.hex", l4c);
    $readmemh("dv/unit/vectors/sg_l5_counts.hex", l5c);
    $readmemh("dv/unit/vectors/sg_l5_params.hex", l5p);
    $readmemh("dv/unit/vectors/sg_l6_counts.hex", l6c);
    $readmemh("dv/unit/vectors/sg_l6_params.hex", l6p);
    $readmemh("dv/unit/vectors/lut.hex",          lutv);

    // ---- build the 6-descriptor stream (== tb_argus_e2e, + req_addr/lut_addr) --
    //          op cin         cout       hin   win   hout    wout   k st pd al flg  ina  ina2 wa   outa  ra   la
    pack_desc(drecs[0], 0, l1c[1],    l1c[0],    l1c[4],l1c[5],l1c[4],l1c[5], 3,1,1, 1, 0,   IN0, 0,   WB1, R1, PB1, LUTB);
    pack_desc(drecs[1], 2, l2c[2]*16, l2c[2]*16, l2c[3],l2c[4],l2c[9],l2c[10],2,2,0, 0, 0,   R1,  0,   0,   R2,  0,  0);
    pack_desc(drecs[2], 0, l3c[1],    l3c[0],    l3c[4],l3c[5],l3c[4],l3c[5], 3,1,1, 1, 0,   R2,  0,   WB3, R3, PB3, LUTB);
    pack_desc(drecs[3], 3, l4c[1]*16, l4c[1]*16, l4c[2],l4c[3],l4c[4],l4c[5], 1,1,0, 0, 0,   R3,  0,   0,   R4,  0,  0);
    pack_desc(drecs[4], 5, l5c[1]*16, l5c[1]*16, l5c[2],l5c[3],l5c[2],l5c[3], 1,1,0, 0, 0,   R4,  R1,  0,   R5, PB5, 0);
    pack_desc(drecs[5], 4, 16,        l6c[1]*16, l6c[2],l6c[3],l6c[2],l6c[3], 1,1,0, 0, 8'd1,R5,  R4,  0,   R6, PB6, 0);

    // ---- place EVERYTHING the chip will fetch into the off-chip device ----
    // input image @ IN0
    $readmemh("dv/unit/vectors/sg_l1_ibuf.hex", u_dev.xmem, IN0);
    // L1 + L3 packed weight tiles
    ng = l1c[7]*l1c[2];
    for (g=0;g<ng;g=g+1)
      for (k=0;k<K;k=k+1) begin
        wword='0; for(j=0;j<N;j=j+1) wword[j*W_W +: W_W]=l1w[(g*K+k)*N+j][W_W-1:0];
        u_dev.xmem[WB1+g*NWORDS+k]=wword;
      end
    ng = l3c[7]*l3c[2];
    for (g=0;g<ng;g=g+1)
      for (k=0;k<K;k=k+1) begin
        wword='0; for(j=0;j<N;j=j+1) wword[j*W_W +: W_W]=l3w[(g*K+k)*N+j][W_W-1:0];
        u_dev.xmem[WB3+g*NWORDS+k]=wword;
      end

    // ---- activation LUT (256 B = 16 DW words) @ LUTB (shared by L1 & L3) ----
    for (g=0;g<16;g=g+1) begin
      wword='0; for(j=0;j<16;j=j+1) wword[j*8 +: 8]=lutv[g*16+j][7:0];
      u_dev.xmem[LUTB+g]=wword;
    end

    // ---- L1 conv PARAM BLOCK @ PB1: [z_out,za,n_oct,rsvd] + [bias,M0,n]*noct*16
    nocta = l1c[7];
    for (g=0; g < (1 + 12*nocta); g=g+1) u_dev.xmem[PB1+g] = '0;   // zero pad
    xw32(PB1, 0, l1zout[0]);
    xw32(PB1, 1, l1c[8]);                 // za in low 8 bits
    xw32(PB1, 2, nocta[31:0]);
    for (po=0; po<nocta*16; po=po+1) begin
      xw32(PB1, 4+po*3+0, l1bias[po]);
      xw32(PB1, 4+po*3+1, l1mant[po]);
      xw32(PB1, 4+po*3+2, l1n[po]);
    end
    // ---- L3 conv PARAM BLOCK @ PB3 ----
    nocta = l3c[7];
    for (g=0; g < (1 + 12*nocta); g=g+1) u_dev.xmem[PB3+g] = '0;
    xw32(PB3, 0, l3zout[0]);
    xw32(PB3, 1, l3c[8]);
    xw32(PB3, 2, nocta[31:0]);
    for (po=0; po<nocta*16; po=po+1) begin
      xw32(PB3, 4+po*3+0, l3bias[po]);
      xw32(PB3, 4+po*3+1, l3mant[po]);
      xw32(PB3, 4+po*3+2, l3n[po]);
    end
    // ---- L5 eltwise PARAM BLOCK @ PB5: [za,zb,zo,am,bm,om,ash,bsh,osh] ----
    for (g=0;g<3;g=g+1) u_dev.xmem[PB5+g] = '0;
    for (po=0; po<9; po=po+1) xw32(PB5, po, l5p[po]);
    // ---- L6 concat PARAM BLOCK @ PB6: [zin0,m0,sh0,zin1,m1,sh1,zout] ----
    for (g=0;g<2;g=g+1) u_dev.xmem[PB6+g] = '0;
    xw32(PB6, 0, l6p[0]); xw32(PB6, 1, l6p[1]); xw32(PB6, 2, l6p[2]);  // input 0
    xw32(PB6, 3, l6p[3]); xw32(PB6, 4, l6p[4]); xw32(PB6, 5, l6p[5]);  // input 1
    xw32(PB6, 6, l6p[6]);                                              // cc_zout

    // ---- descriptor stream (3 words/record, LSB word first) @ DBASE ----
    for (ii=0; ii<NREC; ii=ii+1)
      for (g=0; g<NW; g=g+1)
        u_dev.xmem[DBASE + ii*NW + g] = drecs[ii][g*DWW +: DWW];

    rst_n=0; @(negedge clk); @(negedge clk); rst_n=1; @(negedge clk);

    // ================= FIRMWARE: configure + GO =================
    bwrite(R_BASE, DBASE);
    bwrite(R_CNT,  NREC);
    bwrite(R_CTRL, 32'h0000_0001);            // GO

    // ---- FIRMWARE: poll STATUS until DONE (bit1) AND link idle (bit4) ----
    timeout=0; rd=0;
    while ((rd[1] !== 1'b1 || rd[4] === 1'b1) && timeout < 200000) begin
      bread(R_STAT, rd);
      timeout=timeout+1;
    end
    if (rd[1] !== 1'b1) begin errors=errors+1; $display("  never reached DONE (timeout)"); end
    if (rd[4] === 1'b1) begin errors=errors+1; $display("  link still busy at DONE (timeout)"); end

    // ================= CHECK: device memory vs oracle, per layer =================
    $readmemh("dv/unit/vectors/sg_l1_y.hex", cy); check_region(R1, l1c[7], l1c[3], "L1conv");
    $readmemh("dv/unit/vectors/sg_l2_y.hex", cy); check_region(R2, l2c[2], l2c[0], "L2pool");
    $readmemh("dv/unit/vectors/sg_l3_y.hex", cy); check_region(R3, l3c[7], l3c[3], "L3conv");
    $readmemh("dv/unit/vectors/sg_l4_y.hex", cy); check_region(R4, l4c[1], l4c[0], "L4up2");
    $readmemh("dv/unit/vectors/sg_l5_y.hex", cy); check_region(R5, l5c[1], l5c[0], "L5elt");
    $readmemh("dv/unit/vectors/sg_l6_y.hex", cy); check_region(R6, l6c[1], l6c[0], "L6concat");

    if (errors==0)
      $display("TB tb_argus_param: PASS (firmware GO -> %0d descriptors + per-layer PARAM BLOCKS + LUTs fetched over the link, NO harness sideband, all layers bit-exact vs the oracle in device memory)", NREC);
    else
      $display("TB tb_argus_param: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
