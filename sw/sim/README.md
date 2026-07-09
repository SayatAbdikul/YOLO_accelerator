# `sw/sim` — golden model (the verification oracle)

The bit-exact golden model lives in the `argus` package (one stack, see
[`../README.md`](../README.md)). The "sim" role = the oracle that every RTL block
is checked against:

- `argus.fixed` — gemmlowp-exact fixed-point primitives
- `argus.ops` — bit-exact integer operators
- `argus.activations` — INT8→INT8 activation LUTs
- `argus.graph` — Graph IR + runner; `Graph.run(x, dump_dir=...)` writes per-layer
  golden vectors (`.npz` + `manifest.json`) into `dv/golden/`
- `argus.refnet` — synthetic nano-YOLO

Generate golden vectors: `python3 scripts/run_phase1.py`.
