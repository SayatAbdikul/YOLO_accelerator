# `sw/compiler` — descriptor compiler (HW/SW contract)

- `argus.descriptor` — **Descriptor format v0**, frozen (doc 02 §5.1): 48-byte
  records, bit-packing, validation, binary blob + JSON. Change only by bumping
  `FORMAT_VERSION` and updating the doc together.
- `argus.compiler` — Graph IR → descriptor list + packed weight blob
  (weight-stationary 16×16 load order) + per-channel requant tables + activation
  LUTs + external memory map. Emits the bytes/frame roofline estimate.

Produce artifacts: `python3 scripts/run_phase1.py` → `build/phase1/`
(`descriptors.bin/.json`, `weights.bin`, `requant.bin`, `luts.bin`, `memmap.json`).
