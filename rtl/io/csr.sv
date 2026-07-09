//============================================================================
// csr.sv — Phase-4 step 4.4b (part iii): the firmware control/status surface.
//
// A tiny memory-mapped register block on the PicoRV32 NATIVE memory interface
// (mem_valid/mem_ready/mem_addr/mem_wdata/mem_wstrb/mem_rdata). It is how the
// decode/NMS firmware (sw/runtime) configures and kicks the accelerator and
// polls for completion — the software-visible face of the chip. The bus is a
// single-cycle slave: mem_ready pulses for one cycle per access (registered, so
// there is no combinational valid->ready path back into the core).
//
//   Register map (word index = mem_addr[7:2]; byte offsets shown):
//     0x00 CTRL   (W)  bit0 = GO  -> 1-cycle `go` pulse; also clears DONE.
//     0x04 STATUS (R)  bit0 BUSY(kick) bit1 DONE(sticky) bit2 LD_BUSY
//                      bit3 SEQ_BUSY   bit4 LINK_BUSY
//     0x08 DESC_BASE  (RW) off-chip word address of the descriptor stream.
//     0x0C DESC_COUNT (RW) number of descriptor records to load.
//     0x10 ZA         (RW) conv pad / input zero-point sideband (signed INT8).
//
// `done` is sticky: set by the kick FSM's `done_set` pulse when a whole run
// finishes, cleared when firmware writes GO (start of the next run). Firmware
// thus does: program BASE/COUNT/ZA -> write GO -> poll STATUS until DONE.
//============================================================================
module csr
  import argus_pkg::*;
#(
  parameter int EXT_AW = 16,
  parameter int IDXW   = 8
)(
  input  logic        clk,
  input  logic        rst_n,
  // ---- PicoRV32 native memory interface (slave) ----
  input  logic        mem_valid,
  input  logic [31:0] mem_addr,
  input  logic [31:0] mem_wdata,
  input  logic [3:0]  mem_wstrb,
  output logic        mem_ready,
  output logic [31:0] mem_rdata,
  // ---- config outputs ----
  output logic                go,            // 1-cycle kick pulse
  output logic [EXT_AW-1:0]   desc_base,
  output logic [IDXW-1:0]     desc_count,
  output logic signed [ACT_W-1:0] za,
  // ---- status inputs ----
  input  logic        busy_in,               // kick FSM busy
  input  logic        ld_busy,
  input  logic        seq_busy,
  input  logic        link_busy,
  input  logic        done_set               // 1-cycle pulse: run complete
);
  localparam logic [5:0] A_CTRL = 6'd0, A_STAT = 6'd1, A_BASE = 6'd2,
                         A_CNT  = 6'd3, A_ZA   = 6'd4;

  wire [5:0] widx = mem_addr[7:2];

  // ---- zero-wait-state handshake: accept each access in a single cycle. The
  //      master (PicoRV32) drives mem_valid registered, so ready=valid forms no
  //      combinational loop; it holds valid for exactly the one ready cycle.
  assign mem_ready = mem_valid;

  wire acc    = mem_valid;                     // transaction completes this cycle
  wire wr_acc = acc & (|mem_wstrb);
  wire rd_acc = acc & ~(|mem_wstrb);          // (rd_acc unused: rdata is comb)

  // ---- config registers ----
  logic [EXT_AW-1:0]   base_q;
  logic [IDXW-1:0]     cnt_q;
  logic signed [ACT_W-1:0] za_q;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      base_q <= '0; cnt_q <= '0; za_q <= '0;
    end else if (wr_acc) begin
      case (widx)
        A_BASE: base_q <= mem_wdata[EXT_AW-1:0];
        A_CNT:  cnt_q  <= mem_wdata[IDXW-1:0];
        A_ZA:   za_q   <= mem_wdata[ACT_W-1:0];
        default: ;
      endcase
    end
  end
  assign desc_base  = base_q;
  assign desc_count = cnt_q;
  assign za         = za_q;

  // ---- GO pulse ----
  assign go = wr_acc & (widx == A_CTRL) & mem_wdata[0];

  // ---- sticky DONE ----
  logic done_q;
  always @(posedge clk or negedge rst_n)
    if (!rst_n)        done_q <= 1'b0;
    else if (go)       done_q <= 1'b0;
    else if (done_set) done_q <= 1'b1;

  // ---- read mux (combinational) ----
  logic [31:0] rdata;
  always @* begin
    rdata = 32'b0;
    case (widx)
      A_STAT: rdata = {27'b0, link_busy, seq_busy, ld_busy, done_q, busy_in};
      A_BASE: rdata = {{(32-EXT_AW){1'b0}}, base_q};
      A_CNT:  rdata = {{(32-IDXW){1'b0}},  cnt_q};
      A_ZA:   rdata = {{(32-ACT_W){za_q[ACT_W-1]}}, za_q}; // sign-extend INT8
      default: rdata = 32'b0;
    endcase
  end
  assign mem_rdata = rdata;

  // rd_acc is informational only (reads are combinational); keep lint quiet.
  // verilator lint_off UNUSED
  wire _unused_rd = rd_acc;
  // verilator lint_on UNUSED
endmodule
