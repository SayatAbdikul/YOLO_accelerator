#!/usr/bin/env bash
#============================================================================
# run_fw_tests.sh — Phase-4 step 4.4b firmware unit tests.
#   1. host build  : gcc compile of the decode/NMS firmware + test driver
#   2. rv32im build: cross-COMPILE the firmware for the PicoRV32 ISA (object),
#                    then LINK a RISC-V ELF (default multilib) to prove exp /
#                    soft-float resolve via newlib libm.
#   3. validate    : run the host firmware vs the decode.py oracle (gen_check.py)
#
# Note: this newlib toolchain ships only the default (rv64) multilib
# (`--print-multi-lib` == ".;"), so a full rv32im/ilp32 LINK has no matching
# libc/libm; we therefore compile the firmware object at -march=rv32im (proves
# PicoRV32-ISA codegen) and link the libm-resolution proof at the default arch.
# RTL suite is unaffected (run scripts/run_rtl_units.sh separately).
#============================================================================
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RT="$ROOT/sw/runtime"
OUT=/tmp/argus_fw
mkdir -p "$OUT"
rc=0

RV=riscv64-unknown-elf-gcc

echo "== [1/3] host build =="
gcc -O2 -Wall -Wextra -std=c11 \
    "$RT/argus_decode.c" "$RT/test/decode_test.c" -o "$OUT/decode_test" -lm \
  && echo "  host decode_test OK" || { echo "  host build FAIL"; rc=1; }

echo "== [2/3] riscv firmware build =="
$RV -march=rv32im -mabi=ilp32 -O2 -Wall \
    -c "$RT/argus_decode.c" -o "$OUT/argus_decode.rv32im.o" \
  && echo "  rv32im (PicoRV32 ISA) object OK" || { echo "  rv32im object FAIL"; rc=1; }
$RV -O2 -Wall -specs=nosys.specs \
    "$RT/argus_decode.c" "$RT/test/rv_link_main.c" -o "$OUT/argus_fw.elf" -lm \
  && echo "  riscv link OK (exp resolves via newlib libm)" \
  || { echo "  riscv link FAIL"; rc=1; }

echo "== [3/3] validate firmware vs decode.py oracle =="
python3 "$RT/test/gen_check.py" "$OUT/decode_test" || rc=1

if [ $rc -eq 0 ]; then echo "FW TESTS: ALL PASS"; else echo "FW TESTS: FAIL"; fi
exit $rc
