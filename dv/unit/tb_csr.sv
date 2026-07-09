//============================================================================
// tb_csr.sv — Phase-4 step 4.4b (part iii): the firmware control/status surface.
//
// Emulates a PicoRV32 native-bus master poking the csr register block and checks:
//   (a) DESC_BASE / DESC_COUNT / ZA are readable-after-writable (ZA sign-extends);
//   (b) STATUS reflects the live busy/done inputs in the right bit positions;
//   (c) writing CTRL.GO produces an exactly-1-cycle `go` pulse;
//   (d) DONE is sticky (set by done_set) and cleared by the next GO.
// Run from repo root.
//============================================================================
module tb_csr import argus_pkg::*; ();
  localparam int EXT_AW = 16;
  localparam int IDXW   = 8;

  // register byte offsets
  localparam [31:0] R_CTRL = 32'h00, R_STAT = 32'h04, R_BASE = 32'h08,
                    R_CNT  = 32'h0C, R_ZA   = 32'h10;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n;

  // ---- native bus ----
  logic        mem_valid;
  logic [31:0] mem_addr, mem_wdata;
  logic [3:0]  mem_wstrb;
  logic        mem_ready;
  logic [31:0] mem_rdata;

  // ---- csr side ----
  logic                go;
  logic [EXT_AW-1:0]   desc_base;
  logic [IDXW-1:0]     desc_count;
  logic signed [ACT_W-1:0] za;
  logic                busy_in, ld_busy, seq_busy, link_busy, done_set;

  csr #(.EXT_AW(EXT_AW), .IDXW(IDXW)) u_csr (
    .clk(clk), .rst_n(rst_n),
    .mem_valid(mem_valid), .mem_addr(mem_addr), .mem_wdata(mem_wdata),
    .mem_wstrb(mem_wstrb), .mem_ready(mem_ready), .mem_rdata(mem_rdata),
    .go(go), .desc_base(desc_base), .desc_count(desc_count), .za(za),
    .busy_in(busy_in), .ld_busy(ld_busy), .seq_busy(seq_busy),
    .link_busy(link_busy), .done_set(done_set));

  integer errors;
  integer go_count;
  logic [31:0] rd;

  always @(posedge clk) if (rst_n && go) go_count = go_count + 1;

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

  task automatic chk(input [31:0] got, input [31:0] exp, input [127:0] tag);
    begin
      if (got !== exp) begin
        errors = errors + 1;
        $display("  %0s: got %08h exp %08h", tag, got, exp);
      end
    end
  endtask

  initial begin
    errors = 0; go_count = 0;
    mem_valid = 0; mem_addr = 0; mem_wdata = 0; mem_wstrb = 0;
    busy_in = 0; ld_busy = 0; seq_busy = 0; link_busy = 0; done_set = 0;

    rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1; @(negedge clk);

    // ---- (a) config registers read-after-write ----
    bwrite(R_BASE, 32'h0000_1234); bread(R_BASE, rd); chk(rd, 32'h0000_1234, "BASE");
    bwrite(R_CNT,  32'h0000_0007); bread(R_CNT,  rd); chk(rd, 32'h0000_0007, "COUNT");
    bwrite(R_ZA,   32'h0000_00FB); bread(R_ZA,   rd); chk(rd, 32'hFFFF_FFFB, "ZA(sext)");
    if (desc_base !== 16'h1234) begin errors=errors+1; $display("  desc_base out %04h", desc_base); end
    if (desc_count !== 8'h07)   begin errors=errors+1; $display("  desc_count out %02h", desc_count); end
    if (za !== -8'sd5)          begin errors=errors+1; $display("  za out %0d", za); end

    // ---- (b) STATUS bit mapping ----
    busy_in = 1; ld_busy = 1; seq_busy = 0; link_busy = 1; @(negedge clk);
    bread(R_STAT, rd);
    // bit0 busy, bit1 done(0), bit2 ld_busy, bit3 seq_busy(0), bit4 link_busy
    chk(rd, 32'h0000_0015, "STATUS(b/ld/link)");
    busy_in = 0; ld_busy = 0; link_busy = 0; @(negedge clk);

    // ---- (c) CTRL.GO is a 1-cycle pulse ----
    go_count = 0;
    bwrite(R_CTRL, 32'h0000_0001);
    @(negedge clk); @(negedge clk);
    if (go_count != 1) begin errors=errors+1; $display("  GO pulse count %0d != 1", go_count); end

    // a CTRL write WITHOUT bit0 must NOT pulse go
    go_count = 0;
    bwrite(R_CTRL, 32'h0000_0000);
    @(negedge clk); @(negedge clk);
    if (go_count != 0) begin errors=errors+1; $display("  spurious GO (count %0d)", go_count); end

    // ---- (d) DONE sticky + clear-on-GO ----
    done_set = 1; @(negedge clk); done_set = 0; @(negedge clk);
    bread(R_STAT, rd);
    if (rd[1] !== 1'b1) begin errors=errors+1; $display("  DONE not sticky after done_set"); end
    bwrite(R_CTRL, 32'h0000_0001);     // GO clears DONE
    @(negedge clk);
    bread(R_STAT, rd);
    if (rd[1] !== 1'b0) begin errors=errors+1; $display("  DONE not cleared by GO"); end

    if (errors == 0)
      $display("TB tb_csr: PASS (config RW + sign-extend, STATUS mapping, 1-cycle GO, sticky DONE)");
    else
      $display("TB tb_csr: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
