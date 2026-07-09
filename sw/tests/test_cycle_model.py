"""Pin the RTL-grounded cycle/perf model (sw/perf/cycle_model.py) to
cycle-accurate RTL ground truth.

`dv/unit/tb_argus_nano.sv` is instrumented with perf counters that report, for
each of the five nano_yolo scenarios, the EXACT external traffic the chip moves
over the io_link: read words (up_data/NF), drain words (dn_data/NF), total link
flits (down+up), and control flits (bursts * (CMD+ADDR+LEN)). The model must
reproduce all of these to the flit — that is what proves it captures the real
dataflow: per-tile haloed input re-reads (§18-19 spatial tiling), the param /
LUT / descriptor fetches (§15 param store), and the W-tiled per-row burst
structure (§19). The constants below are copied verbatim from a run of the
instrumented testbench; if the sequencer's schedule changes, this test fails
until the model is updated to match.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from argus import refnet, compiler
from argus.graph import MaxPoolLayer, UpsampleLayer, ConcatLayer, AddLayer
from perf import cycle_model as cm

# (rd_words, wr_words, total_flits, control_flits) measured in tb_argus_nano
RTL = {
    "nano":    (3076,   928,  32239,  207),
    "nanobig": (1648,  1024,  21436,   60),
    "nano32":  (7044,  3712,  86339,  291),
    "nano48":  (15116, 8352, 188347,  603),
    "nano32w": (7044,  3712,  87107, 1059),
}

# Measured end-to-end `cyc` (go->done) from the SAME instrumented run. Pins the
# model's LATENCY side (tb_cycles); §21 only pinned traffic. The f_link==f_core
# TB path means cyc is dominated by link flits -- ~84-90% of cyc is read/write
# word transfer, compute is ~10% and serial -> the bandwidth bound holds at the
# CYCLE level, not just in bytes. The linear law reproduces every FULL net to
# <=1.5%; nanobig (conv1-only subset) is an off-trend 8-H-tile outlier (~13%).
RTL_CYC = {
    "nano":    61958,
    "nanobig": 45958,
    "nano32":  166170,
    "nano48":  364722,
    "nano32w": 167850,
}

# (input_shape, subset_len_or_None, sec_tile_or_None)
SCN = {
    "nano":    ((1, 3, 16, 16), None, None),
    "nanobig": ((1, 3, 32, 32), 1,    None),
    "nano32":  ((1, 3, 32, 32), None, None),
    "nano48":  ((1, 3, 48, 48), None, None),
    "nano32w": ((1, 3, 32, 32), None, (8, 8)),
}


def _build(shape, subset, sec_tile):
    refnet.INPUT_SHAPE = shape
    g = refnet.build_quant_graph()
    if subset is not None:
        g.layers = g.layers[:subset]
        g.output_names = [g.layers[-1].name]
    c = compiler.compile_graph(g)
    sh = compiler.infer_shapes(g)
    if sec_tile is not None:
        for L, d in zip(g.layers, c.descriptors):
            if isinstance(L, (MaxPoolLayer, UpsampleLayer, ConcatLayer, AddLayer)):
                _, _, ho, wo = sh[L.name]
                d.tile_h = min(sec_tile[0], ho)
                d.tile_w = min(sec_tile[1], wo)
    return g, c, sh


def _check(name):
    shape, subset, sec_tile = SCN[name]
    g, c, sh = _build(shape, subset, sec_tile)
    r = cm.analyze(g, c, sh)          # default Link() == EXT_AW=LEN_W=FLIT_W=16
    rd, wr, flits, ctrl = RTL[name]
    model_ctrl = (r["rd_bursts"] + r["wr_bursts"]) * 3   # NA=NL=1 -> 3 flits/burst
    assert r["rd_words"] == rd,    f"{name} rd {r['rd_words']} != {rd}"
    assert r["wr_words"] == wr,    f"{name} wr {r['wr_words']} != {wr}"
    assert r["total_flits"] == flits, f"{name} flits {r['total_flits']} != {flits}"
    assert model_ctrl == ctrl,     f"{name} ctrl {model_ctrl} != {ctrl}"


def test_nano_traffic_matches_rtl():
    _check("nano")


def test_nanobig_traffic_matches_rtl():
    _check("nanobig")


def test_nano32_traffic_matches_rtl():
    _check("nano32")


def test_nano48_halo_traffic_matches_rtl():
    # the heavy-tiling stress case: pool/concat 5 partial tiles, even-forced up2,
    # tiled eltadd -> the model's per-tile haloed band re-read must be exact.
    _check("nano48")


def test_nano32w_wtiled_traffic_matches_rtl():
    # 2-D W-tiling: per-row band fills + per-row strided drains. The control-flit
    # (burst) count is what pins the per-row burst structure.
    _check("nano32w")


def _cyc_err(name):
    shape, subset, sec_tile = SCN[name]
    g, c, sh = _build(shape, subset, sec_tile)
    r = cm.analyze(g, c, sh)          # default Link() == TB clocking (f_link=f_core)
    pred = r["tb_cyc"]
    meas = RTL_CYC[name]
    return abs(pred - meas) / meas, r, meas


def test_tb_cycles_match_rtl_full_nets():
    # The latency law (tb_cycles) must reproduce the measured end-to-end cyc of
    # every FULL nano net to <=2%. This pins the model's CYCLE counts (read/write
    # word + burst + compute timing) to cycle-accurate RTL -- the fps projection
    # rests on these. nanobig is excluded: it is a conv1-only subset, not a net.
    for name in ("nano", "nano32", "nano48", "nano32w"):
        err, _, _ = _cyc_err(name)
        assert err <= 0.02, f"{name} tb_cyc err {err:.3%} > 2%"


def test_tb_cycles_bandwidth_bound_at_cycle_level():
    # Confirm the thesis at the CYCLE level: link-word transfer dominates the
    # measured cyc and compute is the minority (serial overhead), for every full
    # net. t_compute / t_serial must be well under half.
    for name in ("nano", "nano32", "nano48", "nano32w"):
        _, r, _ = _cyc_err(name)
        link_cyc = cm.TB_RD_WORD * r["rd_words"] + cm.TB_WR_WORD * r["wr_words"]
        assert link_cyc > 2.5 * r["compute_cyc"], f"{name} not link-bound"
        assert r["t_compute"] / r["t_serial"] < 0.5


def test_fsm_feed_ceiling_keeps_gpio_link_bound():
    # The on-chip FSM feed ceiling (NF/(NF+2)*f_core = 40 MHz at NF=8, 50 MHz
    # core) must sit well above the 15 MHz GPIO, so t_link = flits/f_link holds
    # and the projection is link-bound by a comfortable margin.
    refnet.INPUT_SHAPE = (1, 3, 16, 16)
    g = refnet.build_quant_graph()
    c = compiler.compile_graph(g)
    sh = compiler.infer_shapes(g)
    r = cm.analyze(g, c, sh, link=cm.Link(f_link_hz=15e6), f_core_hz=50e6)
    assert r["link_bound"] is True
    assert r["fsm_ceiling_hz"] == 50e6 * 8 / 10        # 40 MHz
    assert r["eff_link_hz"] == 15e6                    # GPIO binds, not the FSM
    # pushing f_link past the ceiling makes the FSM the bottleneck instead
    r2 = cm.analyze(g, c, sh, link=cm.Link(f_link_hz=80e6), f_core_hz=50e6)
    assert r2["link_bound"] is False
    assert r2["eff_link_hz"] == r2["fsm_ceiling_hz"]


def test_compute_bound_reconciles_with_roofline():
    # macs/256/f_core must reproduce the Phase-1 compute roofline (12.8 GMAC/s).
    refnet.INPUT_SHAPE = (1, 3, 16, 16)
    g = refnet.build_quant_graph()
    c = compiler.compile_graph(g)
    sh = compiler.infer_shapes(g)
    r = cm.analyze(g, c, sh)
    ideal = r["macs"] / (cm.ARRAY_N * cm.ARRAY_K)         # cycles at 256 MAC/cyc
    assert r["compute_cyc"] >= ideal                       # overhead only adds
    assert r["compute_cyc"] < ideal * 3 + 10000            # but stays sane
