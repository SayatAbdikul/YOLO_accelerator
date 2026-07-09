# Argus‑130 — Constraints, Budgets & Roofline

Every number that bounds the design, with sources. **The architecture is derived from this page.**
All figures verified against primary sources (SKY130/SkyWater docs, OpenLane/OpenROAD, OpenRAM,
Caravel datasheet, Ultralytics/Darknet, Eyeriss/Gemmini/NVDLA papers). Estimates are flagged `[est]`.

---

## 1. Process: SkyWater SKY130

| Parameter | Value | Note |
|---|---|---|
| Node | 130 nm drawn | |
| Core supply | **1.8 V** | I/O devices 3.3 V/5 V |
| Routing | **5 metals** (met1–met5) + li1 local interconnect | li1 ≈ intra‑cell only; usable signal routing met1–met5 |
| Std‑cell lib | **`sky130_fd_sc_hd`** | workhorse for OpenLane; row height **2.72 µm** |
| DFF area | **20.0 µm²** (`dfxtp_1`) | |
| Full‑adder area | **20.0 µm²** (`fa_1`) | |
| NAND2/INV (1 GE) | **3.75 µm²** | the gate‑equivalent unit |
| 8×8 multiplier | **~1.5–2.5 k µm²** `[est]` | ~250–400 GE + routing; confirm by synthesis |

**Clock frequency (post‑signoff, OpenLane2 on `sky130hd`) — the reality, not the datasheet:**
- Small RISC‑V (PicoRV32 class): **~50 MHz** guaranteed (Caravel ships its PicoRV32 at ~50 MHz over PVT).
- Datapath / MAC‑heavy: **~50 MHz safe, ~100 MHz optimistic** `[est]`, dropping toward 25–50 MHz when a
  wide combinational multiply sits on the critical path.
- **Anything touching an OpenRAM macro:** the official OpenLane OpenRAM tutorial design closed at
  **40 MHz** (10 ns failed). The macro itself characterizes at <2.5 ns access, but *integrated*
  timing is ~40 MHz.

➡ **Design target: 50 MHz signoff; pipeline so SRAM‑adjacent paths still make 40 MHz.** Quote
performance at both. The PLL can make 90–215 MHz but the std‑cell core won't run there reliably.

---

## 2. On‑chip memory (the area driver)

| Memory | Density | Notes |
|---|---|---|
| **OpenRAM** (pre‑hardened, 1rw1r, byte‑write) | **~5 KB/mm²** (≈40 Kb/mm²) | `1kB 32×256 = 0.19 mm²`; also 2 KB, 4 KB (128‑bit word), 16 KB (32×4096); integrated ~40 MHz, <2.5 ns access |
| **DFFRAM** (std‑cell, latch‑based) | **~3.25 KB/mm²** (≈26 Kb/mm²) | no macro/hard‑IP; great for small register files/scratchpads |
| RTL‑inferred FF array | ~0.9 KB/mm² (7–9 Kb/mm²) | avoid for bulk storage |

**Consequence:** SKY130 SRAM is **~10–50× sparser** than a modern node. The whole point of the
architecture is to *need little of it*. (Precedent: OpenSpike spent **33.3 mm² for ~1 M binarized
weights** on this node — on‑chip storage, not MACs, sets area at 130 nm.)

---

## 3. Tape‑out vehicle: Caravel / chipIgnite

| Constraint | Value | Design impact |
|---|---|---|
| User area | **~2.92 × 3.52 mm ≈ 10.3 mm²** (confirm vs golden wrapper; datasheet also says 2.8×2.8) | hard area budget |
| Total die | 3.2 × 5.3 mm (WLCSP) | fixed |
| **Off‑chip memory** | **NONE** (no DRAM/HyperRAM/DDR/parallel‑SRAM PHY) | **the defining constraint** |
| GPIO | **38 pads, ~33 usable**, reliable only ~**10–20 MHz** | not a high‑BW path; build a custom link |
| Control bus | **Wishbone 32‑bit**, PicoRV32 *master* / user *slave*, base `0x3000_0000` | config/CSR, slow bulk |
| Logic Analyzer | **128‑bit** CPU↔user probes | wide control/observability, slow bulk |
| Interrupts | `user_irq` lines | layer/frame‑done signaling |
| Mgmt CPU | **PicoRV32** RV32IMC @ ~50 MHz, ~32 KB firmware RAM (not user‑usable) | runs orchestration + NMS |
| Clock | ext clock ~10 MHz; on‑chip PLL/DCO 90–215 MHz; user core ~50 MHz max | design ≤ 50 MHz |
| Power | user domains vccd1/vccd2 (1.8 V) + vdda1/2 (3.3 V); **IR‑drop is the limiter** | tie vccd1+vccd2; dense PDN |
| Status (2025–26) | Efabless shut **Mar 2025**; **ChipFoundry** continues Caravel/SKY130 (~$15k, ~5 mo, 2–3 shuttles/yr) | confirm shuttle dates live |

**The single most important fact on this page:** *there is no fast external memory.* Weights and
intermediate activations cannot stream from DRAM. They must come from an **external "data‑pump"**
(an FPGA or MCU with its own PSRAM/DRAM) across a link we build out of GPIO — realistically
**~40–80 MB/s** with a 16‑bit source‑synchronous (optionally DDR) interface where the *external*
device drives the data strobe. Everything downstream follows from this.

---

## 4. Target‑model demand (see `03_MODELS_AND_OPS.md` for full table)

| Model | Params | GMAC @ native | @256² (×0.38) | Activation (LeakyReLU? depthwise?) |
|---|---|---|---|---|
| YOLOv3‑tiny | 8.86 M | ~2.8 (@416) | ~1.06 | LeakyReLU, **no DW**, anchor‑based |
| **YOLOv4‑tiny** | ~6 M | ~3.45 (@416) | ~1.31 | LeakyReLU, **no DW**, anchor‑based, residual |
| YOLOv5n | 1.9 M | ~2.25 (@640) | ~0.36 | SiLU, no DW, SPPF |

INT8 PTQ with **per‑channel weights** is mandatory; LeakyReLU models quantize cleanly (~1–2 pts),
SiLU models need care/QAT or a ReLU6 retrain. **None of the stock variants use depthwise conv** —
so the array never suffers the depthwise‑underutilization problem. Weights (INT8) = params bytes:
v4‑tiny ≈ **6 MB**, v3‑tiny ≈ **8.9 MB** — far beyond any on‑chip budget ⇒ **stream per frame**.

---

## 5. Roofline (the performance contract)

**Compute ceiling.** 256 MAC × 50 MHz = **12.8 GMAC/s** (25.6 GOP/s); 10.24 GMAC/s @ 40 MHz.

**Bandwidth ceiling.** Per frame, off‑chip traffic ≈ `weights + activation_spill + image/out`.
Weight‑stationary ⇒ weights cross **once/frame**. With tiling, activation spill ≈ 1.5–2.5× the sum of
layer activations (intermediates that don't fit on‑chip get written and re‑read).

**Worked estimate — YOLOv4‑tiny, INT8, util η, data‑pump BW:**

| Input | GMAC | Compute‑bound fps (η=0.6, 50 MHz) | Per‑frame traffic `[est]` | BW‑bound fps @40 / @80 MB/s |
|---|---|---|---|---|
| 416² | 3.45 | ~2.2 | ~22–36 MB | ~1.1–1.8 / ~2.2–3.6 |
| 320² | ~2.0 | ~3.8 | ~14–22 MB | ~1.8–2.9 / ~3.6–5.7 |
| 256² | 1.31 | ~5.9 | ~12–17 MB | ~2.4–3.3 / ~4.8–6.7 |

➡ **Honest headline: ~2–5 fps for tiny‑YOLO at 256–416 INT8 on Caravel**, roughly co‑limited by
compute and the data‑pump. Levers that move it up: **INT4 weights** (halves the dominant weight
traffic), **layer fusion** (keep activations on‑chip → less spill), lower resolution, and — for a
**standalone** build with a real memory controller — the compute ceiling (~6–12 fps) becomes reachable.

**Implication for array sizing:** because we are near the bandwidth wall, a larger array (e.g. 32×32 =
1024 MAC = 51 GMAC/s) would mostly **idle** on Caravel while burning area/SRAM. **256 MAC is the
right size for this vehicle**; the larger configs are reserved for standalone/other‑PDK builds with
real memory bandwidth.

---

## 6. Area budget (tape‑out config, ~10.3 mm² user area; ~70–80 % usable)

| Block | Area `[est]` | Basis |
|---|---|---|
| 16×16 MAC array (PE + INT32 acc + pipe regs) | **~1.0–1.5 mm²** | 256 × (~1.5–2.5k µm² mult + ~1.3k µm² acc/regs) |
| On‑chip SRAM (~24 KB OpenRAM) | **~4.5–5 mm²** | 24 KB ÷ 5 KB/mm² |
| Requant + LUT activation + pool/upsample/concat/add | **~0.3–0.5 mm²** | |
| Sequencer, CSRs, Wishbone, DMA, GPIO link, address gen | **~0.3–0.5 mm²** | |
| PDN, spacing, routing overhead | folded into 20–30 % margin | |
| **Total** | **~7–8 mm²** of ~10 mm² | leaves margin for IR‑drop/PDN |

If SRAM proves tighter than modeled, the first lever is **reduce on‑chip SRAM and accept more
activation spill** (trades fps for area), then **shrink the array to 8×16**.

---

## Sources
SKY130: skywater-pdk.readthedocs.io; vlsida.github.io/chip-tutorials/sky130.html; sky130_fd_sc_hd LEF.
Freq/SRAM: openlane.readthedocs.io OpenRAM tutorial (40 MHz); efabless/VLSIDA sky130_sram_macros;
AUCOHL/DFFRAM. Caravel: caravel-harness.readthedocs.io; caravel datasheet; chipfoundry.io/faqs;
Efabless shutdown (hackster/eenews). Models: Ultralytics docs; AlexeyAB/pjreddie darknet; arXiv
2207.02696. Dataflow/prior‑art: Eyeriss (eems.mit.edu ISCA'16); Gemmini (arXiv 1911.09925);
NVDLA (nvdla.org); OpenSpike (arXiv 2302.01015); gemmlowp quantization doc; TFLite 8‑bit spec.
