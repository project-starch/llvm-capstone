#!/bin/bash
# The four CRVC bare images (capstone-ariane 796af23d9's b5b2-crvc.S, byte-identical on nb-full 8b8bb0ae8 and nb-spatial
# 282cbfa6b; tests/ here). The wrapper is inc/, gap-batch-bare-2026-12-03's (byte-identical). The capability is minted by
# the test's own path; no CAP_MINT_CSMINT. BOARD_R_CAP x16 is a register the test never names. Every other image in
# images/ is copied byte for byte from its own kit (see 00-README.md) and is built by that kit's build.sh.
# Writes to $OUT (default ./out-rebuild) so a rebuild can be compared against images/ without touching them.
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd); L=$B/../sup-bare-2026-10-03-ladder
CROSS=${CAPSTONE_RV_CROSS:-riscv64-unknown-elf-}; OUT=${OUT:-$B/out-rebuild}
mkdir -p "$OUT"
for a in "crvc:" "crvc-sret:-DCV_SRET" "crvc-off:-DCV_OFF" "crvc-smode:-DCV_SMODE"; do
  n=${a%%:*}; d=${a#*:}
  "${CROSS}gcc" -march=rv64gc -mabi=lp64 -mcmodel=medany -static -nostdlib -nostartfiles \
    -I"$B/inc" -I"$B/tests" -I"$L/env/macros" -I"$L/env/p" \
    -DBOARD_TEST_FILE="\"b5b2-crvc.S\"" -DBOARD_TEST_CH=67 -DBOARD_R_CAP=x16 $d \
    -T "$B/inc/board.ld" "$B/inc/board_wrap.S" -o "$OUT/$n.elf"
  "${CROSS}objcopy" -O binary "$OUT/$n.elf" "$OUT/$n.bin"
  "${CROSS}nm" "$OUT/$n.elf" | awk '$3=="board_rec"{print $1}' | sed 's/^0*//' > "$OUT/$n.rec"
  printf '%-12s %8d bytes  sha256 %s  board_rec %s\n' "$n" "$(stat -c %s "$OUT/$n.bin")" "$(sha256sum "$OUT/$n.bin" | cut -c1-16)" "$(cat "$OUT/$n.rec")"
done
