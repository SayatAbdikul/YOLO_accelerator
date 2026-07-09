# `sw/runtime` — host driver & on-chip firmware

The detection head post-processing (decision D9: in software, not hardware):

- `argus.decode` — anchor box decode (sigmoid/exp, grid, anchors) + class scoring
  + IoU NMS, consuming dequantized head tensors. This is the reference for the
  PicoRV32 firmware and the host-side Python driver.

**Next:** the host driver that loads `build/phase1/*` into the data-pump PSRAM,
streams an image, writes `CTRL.start`, waits on `user_irq`, and calls
`argus.decode.detect` on the read-back heads (doc 04 §1.4).
