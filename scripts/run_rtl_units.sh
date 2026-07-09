#!/usr/bin/env bash
#============================================================================
# run_rtl_units.sh — compile + run the RTL unit testbenches, each bit-exact
# against golden vectors from the numpy oracle.
#
# Primary simulator: iverilog (event-driven, native `#` delays). Verilator's
# --timing needs C++20 <coroutine>, unavailable on this g++ 9.4 toolchain, so
# Verilator is reserved for the (clocked, C++-harnessed) network-level sim.
# RTL convention: `always @*` / `always @(posedge clk)` (iverilog 10.3 lacks
# the always_comb/always_ff keywords; Verilator + yosys accept @*).
# Run from anywhere; cd's to repo root.
#============================================================================
set -u
cd "$(dirname "$0")/.."

IVERILOG=${IVERILOG:-iverilog}
VVP=${VVP:-vvp}
VERILATOR=${VERILATOR:-verilator}
BUILD=build/rtl_units
PKG=rtl/core/argus_pkg.sv

mkdir -p "$BUILD"

# ---- Lint gate (Verilator; stricter than iverilog, validates the synth path
#      for yosys/OpenLane + the network sim). UNUSEDPARAM/SIGNAL are expected at
#      leaf stage (shared params, single-column a_out). ----
LINT="$VERILATOR --lint-only -Wall -Wno-DECLFILENAME -Wno-UNUSEDPARAM -Wno-UNUSEDSIGNAL -Wno-GENUNNAMED"
lint_mod () {  # <top> <srcs...>
  local top=$1; shift
  if ! $LINT --top-module "$top" $PKG "$@" > "$BUILD/lint_$top.log" 2>&1; then
    echo "  LINT FAILED ($top); see $BUILD/lint_$top.log:"; cat "$BUILD/lint_$top.log"; return 1
  fi
  return 0
}
echo "[lint] verilator --lint-only ..."
lrc=0
lint_mod pe         rtl/core/pe.sv                                   || lrc=1
lint_mod pe_col     rtl/core/pe.sv rtl/core/pe_col.sv                || lrc=1
lint_mod mac_array  rtl/core/pe.sv rtl/core/mac_array.sv             || lrc=1
lint_mod requantize rtl/core/requantize.sv                           || lrc=1
lint_mod act_lut    rtl/core/act_lut.sv                              || lrc=1
lint_mod maxpool_win   rtl/core/maxpool_win.sv                       || lrc=1
lint_mod eltwise_add   rtl/core/eltwise_add.sv                       || lrc=1
lint_mod concat_rescale rtl/core/concat_rescale.sv                   || lrc=1
lint_mod sbuf       rtl/core/sbuf.sv                                 || lrc=1
lint_mod sec_engine rtl/core/maxpool_win.sv rtl/core/concat_rescale.sv rtl/core/eltwise_add.sv \
                    rtl/core/sbuf.sv rtl/core/sec_engine.sv          || lrc=1
lint_mod conv_tile  rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv \
                    rtl/core/act_lut.sv rtl/core/conv_tile.sv        || lrc=1
lint_mod abuf       rtl/core/abuf.sv                                 || lrc=1
lint_mod conv_engine rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv \
                    rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv || lrc=1
lint_mod winform    rtl/core/winform.sv                              || lrc=1
lint_mod sram_sp    rtl/core/sram_sp.sv                              || lrc=1
lint_mod dma_fill   rtl/core/dma_fill.sv                             || lrc=1
lint_mod dma_drain  rtl/core/dma_drain.sv                            || lrc=1
lint_mod out_stage  rtl/core/out_stage.sv                            || lrc=1
lint_mod wbuf_loader rtl/core/wbuf_loader.sv                         || lrc=1
lint_mod descriptor rtl/core/descriptor.sv                          || lrc=1
lint_mod conv_seq   rtl/core/descriptor.sv rtl/core/conv_seq.sv      || lrc=1
lint_mod sec_seq    rtl/core/descriptor.sv rtl/core/sec_seq.sv       || lrc=1
lint_mod seq        rtl/core/descriptor.sv rtl/core/conv_seq.sv rtl/core/sec_seq.sv rtl/core/seq.sv || lrc=1
# ---- Phase-4 step 4.4b: firmware control surface (csr/kick/loader/store) ----
lint_mod desc_ram   rtl/io/desc_ram.sv                              || lrc=1
lint_mod desc_loader rtl/io/desc_loader.sv                          || lrc=1
lint_mod kick_fsm   rtl/io/kick_fsm.sv                              || lrc=1
lint_mod csr        rtl/io/csr.sv                                   || lrc=1
lint_mod argus_ctrl rtl/core/descriptor.sv rtl/core/conv_seq.sv rtl/core/sec_seq.sv rtl/core/seq.sv \
                    rtl/io/csr.sv rtl/io/kick_fsm.sv rtl/io/desc_loader.sv rtl/io/desc_ram.sv \
                    rtl/io/argus_ctrl.sv                            || lrc=1
# ---- Phase-4 step 4.5: the integrated accelerator core (control + datapath + io_link) ----
lint_mod argus_core rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv \
                    rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/maxpool_win.sv rtl/core/concat_rescale.sv \
                    rtl/core/eltwise_add.sv rtl/core/sbuf.sv rtl/core/sec_engine.sv rtl/core/sram_sp.sv \
                    rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv \
                    rtl/core/out_stage.sv rtl/core/descriptor.sv rtl/core/conv_seq.sv rtl/core/sec_seq.sv \
                    rtl/core/seq.sv rtl/io/csr.sv rtl/io/kick_fsm.sv rtl/io/desc_loader.sv rtl/io/desc_ram.sv \
                    rtl/io/io_link.sv rtl/io/argus_core.sv          || lrc=1
# ---- Phase-4 step 4.6: the autonomous core with the hardware PARAM STORE ----
lint_mod param_ram    rtl/io/param_ram.sv                          || lrc=1
lint_mod param_loader rtl/io/param_loader.sv                       || lrc=1
lint_mod lut_loader   rtl/io/lut_loader.sv                         || lrc=1
lint_mod argus_core_pp rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv \
                    rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/maxpool_win.sv rtl/core/concat_rescale.sv \
                    rtl/core/eltwise_add.sv rtl/core/sbuf.sv rtl/core/sec_engine.sv rtl/core/sram_sp.sv \
                    rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv \
                    rtl/core/out_stage.sv rtl/core/descriptor.sv rtl/core/conv_seq.sv rtl/core/sec_seq.sv \
                    rtl/core/seq.sv rtl/io/csr.sv rtl/io/kick_fsm.sv rtl/io/desc_loader.sv rtl/io/desc_ram.sv \
                    rtl/io/param_loader.sv rtl/io/param_ram.sv rtl/io/lut_loader.sv \
                    rtl/io/io_link.sv rtl/io/argus_core_pp.sv       || lrc=1
[ $lrc -eq 0 ] && echo "  lint clean" || exit 1
echo

echo "[vectors] regenerating golden vectors ..."
python3 dv/export_vectors.py || exit 1
python3 dv/export_nano.py || exit 1
echo

# run_tb <top> <extra-srcs...>
run_tb () {
  local top=$1; shift
  echo "=== $top ==="
  if ! $IVERILOG -g2012 -o "$BUILD/$top.vvp" $PKG "$@" > "$BUILD/$top.log" 2>&1; then
    echo "  BUILD FAILED (see $BUILD/$top.log):"; cat "$BUILD/$top.log"; return 1
  fi
  # vvp prints $readmemh oversize-array warnings (benign: TBs loop over the
  # real count); keep only the result line.
  $VVP "$BUILD/$top.vvp" 2>&1 | grep -v "WARNING:.*readmemh" > "$BUILD/$top.run"
  grep -E "^TB $top" "$BUILD/$top.run" || { echo "  NO RESULT LINE:"; cat "$BUILD/$top.run"; return 1; }
  grep -q "FAIL" "$BUILD/$top.run" && { sed -n '1,12p' "$BUILD/$top.run"; return 1; }
  return 0
}

rc=0
run_tb tb_fixed      dv/unit/fixed_wrap.sv  dv/unit/tb_fixed.sv      || rc=1
run_tb tb_requantize rtl/core/requantize.sv dv/unit/tb_requantize.sv || rc=1
run_tb tb_pe         rtl/core/pe.sv rtl/core/pe_col.sv dv/unit/tb_pe.sv || rc=1
run_tb tb_mac_array  rtl/core/pe.sv rtl/core/mac_array.sv dv/unit/tb_mac_array.sv || rc=1
run_tb tb_act_lut    rtl/core/act_lut.sv dv/unit/tb_act_lut.sv || rc=1
run_tb tb_secondary  rtl/core/maxpool_win.sv rtl/core/eltwise_add.sv rtl/core/concat_rescale.sv dv/unit/tb_secondary.sv || rc=1
run_tb tb_conv_tile  rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/conv_tile.sv dv/unit/tb_conv_tile.sv || rc=1
run_tb tb_abuf       rtl/core/abuf.sv dv/unit/tb_abuf.sv || rc=1
run_tb tb_conv_engine rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv dv/unit/tb_conv_engine.sv || rc=1
run_tb tb_winform    rtl/core/sram_sp.sv rtl/core/winform.sv dv/unit/tb_winform.sv || rc=1
run_tb tb_conv_winform rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv dv/unit/tb_conv_winform.sv || rc=1
run_tb tb_dma_conv   rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv dv/unit/mem_pump_model.sv dv/unit/tb_dma_conv.sv || rc=1
run_tb tb_io_link    rtl/core/sram_sp.sv rtl/core/dma_fill.sv rtl/core/dma_drain.sv rtl/io/io_link.sv dv/unit/io_link_dev.sv dv/unit/tb_io_link.sv || rc=1
run_tb tb_io_link_wide rtl/core/sram_sp.sv rtl/core/dma_fill.sv rtl/core/dma_drain.sv rtl/io/io_link.sv dv/unit/io_link_dev.sv dv/unit/tb_io_link_wide.sv || rc=1
run_tb tb_dma_drain  rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv dv/unit/mem_pump_model.sv dv/unit/tb_dma_drain.sv || rc=1
run_tb tb_wbuf_conv  rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv dv/unit/mem_pump_model.sv dv/unit/tb_wbuf_conv.sv || rc=1
run_tb tb_layer_conv rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv dv/unit/mem_pump_model.sv dv/unit/tb_layer_conv.sv || rc=1
run_tb tb_chain_conv rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv dv/unit/mem_pump_model.sv dv/unit/tb_chain_conv.sv || rc=1
run_tb tb_sec_path   rtl/core/maxpool_win.sv rtl/core/concat_rescale.sv rtl/core/eltwise_add.sv rtl/core/sbuf.sv rtl/core/sec_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv dv/unit/mem_pump_model.sv dv/unit/tb_sec_path.sv || rc=1
run_tb tb_subgraph   rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/maxpool_win.sv rtl/core/concat_rescale.sv rtl/core/eltwise_add.sv rtl/core/sbuf.sv rtl/core/sec_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv dv/unit/mem_pump_model.sv dv/unit/tb_subgraph.sv || rc=1
run_tb tb_seq_conv   rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv rtl/core/descriptor.sv rtl/core/conv_seq.sv dv/unit/mem_pump_model.sv dv/unit/tb_seq_conv.sv || rc=1
run_tb tb_seq_subgraph rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/maxpool_win.sv rtl/core/concat_rescale.sv rtl/core/eltwise_add.sv rtl/core/sbuf.sv rtl/core/sec_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv rtl/core/descriptor.sv rtl/core/conv_seq.sv rtl/core/sec_seq.sv rtl/core/seq.sv dv/unit/mem_pump_model.sv dv/unit/tb_seq_subgraph.sv || rc=1
run_tb tb_seq_tiled  rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv rtl/core/descriptor.sv rtl/core/conv_seq.sv dv/unit/mem_pump_model.sv dv/unit/tb_seq_tiled.sv || rc=1
run_tb tb_seq_wtiled rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv rtl/core/descriptor.sv rtl/core/conv_seq.sv dv/unit/mem_pump_model.sv dv/unit/tb_seq_wtiled.sv || rc=1
# ---- Phase-4 step 4.4b: firmware control surface ----
run_tb tb_csr        rtl/io/csr.sv dv/unit/tb_csr.sv || rc=1
run_tb tb_desc_load  rtl/io/io_link.sv rtl/io/desc_loader.sv rtl/io/desc_ram.sv rtl/core/descriptor.sv dv/unit/io_link_dev.sv dv/unit/tb_desc_load.sv || rc=1
run_tb tb_ctrl_kick  rtl/io/csr.sv rtl/io/kick_fsm.sv rtl/io/io_link.sv rtl/io/desc_loader.sv rtl/io/desc_ram.sv dv/unit/io_link_dev.sv dv/unit/seq_stub.sv dv/unit/tb_ctrl_kick.sv || rc=1
# ---- Phase-4 step 4.5: full subgraph end-to-end through argus_core (firmware-driven) ----
run_tb tb_argus_e2e  rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/maxpool_win.sv rtl/core/concat_rescale.sv rtl/core/eltwise_add.sv rtl/core/sbuf.sv rtl/core/sec_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv rtl/core/descriptor.sv rtl/core/conv_seq.sv rtl/core/sec_seq.sv rtl/core/seq.sv rtl/io/csr.sv rtl/io/kick_fsm.sv rtl/io/desc_loader.sv rtl/io/desc_ram.sv rtl/io/io_link.sv rtl/io/argus_core.sv dv/unit/io_link_dev.sv dv/unit/tb_argus_e2e.sv || rc=1
# ---- Phase-4 step 4.6: full subgraph end-to-end with the HARDWARE PARAM STORE (no harness sideband) ----
run_tb tb_argus_param rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/maxpool_win.sv rtl/core/concat_rescale.sv rtl/core/eltwise_add.sv rtl/core/sbuf.sv rtl/core/sec_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv rtl/core/descriptor.sv rtl/core/conv_seq.sv rtl/core/sec_seq.sv rtl/core/seq.sv rtl/io/csr.sv rtl/io/kick_fsm.sv rtl/io/desc_loader.sv rtl/io/desc_ram.sv rtl/io/param_loader.sv rtl/io/param_ram.sv rtl/io/lut_loader.sv rtl/io/io_link.sv rtl/io/argus_core_pp.sv dv/unit/io_link_dev.sv dv/unit/tb_argus_param.sv || rc=1
# ---- Phase-4 M5 freeze: the REAL nano_yolo (full 13-layer net + large-P conv tiling) through the param store ----
run_tb tb_argus_nano rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/maxpool_win.sv rtl/core/concat_rescale.sv rtl/core/eltwise_add.sv rtl/core/sbuf.sv rtl/core/sec_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv rtl/core/descriptor.sv rtl/core/conv_seq.sv rtl/core/sec_seq.sv rtl/core/seq.sv rtl/io/csr.sv rtl/io/kick_fsm.sv rtl/io/desc_loader.sv rtl/io/desc_ram.sv rtl/io/param_loader.sv rtl/io/param_ram.sv rtl/io/lut_loader.sv rtl/io/io_link.sv rtl/io/argus_core_pp.sv dv/unit/io_link_dev.sv dv/unit/tb_argus_nano.sv || rc=1
run_tb tb_argus_nano_wide rtl/core/pe.sv rtl/core/mac_array.sv rtl/core/requantize.sv rtl/core/act_lut.sv rtl/core/abuf.sv rtl/core/conv_engine.sv rtl/core/maxpool_win.sv rtl/core/concat_rescale.sv rtl/core/eltwise_add.sv rtl/core/sbuf.sv rtl/core/sec_engine.sv rtl/core/sram_sp.sv rtl/core/winform.sv rtl/core/dma_fill.sv rtl/core/wbuf_loader.sv rtl/core/dma_drain.sv rtl/core/out_stage.sv rtl/core/descriptor.sv rtl/core/conv_seq.sv rtl/core/sec_seq.sv rtl/core/seq.sv rtl/io/csr.sv rtl/io/kick_fsm.sv rtl/io/desc_loader.sv rtl/io/desc_ram.sv rtl/io/param_loader.sv rtl/io/param_ram.sv rtl/io/lut_loader.sv rtl/io/io_link.sv rtl/io/argus_core_pp.sv dv/unit/io_link_dev.sv dv/unit/tb_argus_nano_wide.sv || rc=1

echo
if [ $rc -eq 0 ]; then echo "RTL UNITS: ALL PASS"; else echo "RTL UNITS: FAILURES"; fi
exit $rc
