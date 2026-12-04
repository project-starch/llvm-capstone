#!/bin/bash
# ik-probe bare kit: the I-side miss penalty on every seal from ONE image (tests/ik-probe.S, plain RV64, M only).
# inc/ is tag-burst-bare-2026-12-04's (plain M-store recorder and UART report). BOARD_R_CAP x9: the test never names s1.
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd); L=$B/../sup-bare-2026-10-03-ladder
CROSS=${CAPSTONE_RV_CROSS:-riscv64-unknown-elf-}
mkdir -p "$B/out" "$B/images"
n=ik-probe
"${CROSS}gcc" -march=rv64gc -mabi=lp64 -mcmodel=medany -static -nostdlib -nostartfiles \
  -I"$B/inc" -I"$B/tests" -I"$L/env/macros" -I"$L/env/p" \
  -DBOARD_TEST_FILE="\"ik-probe.S\"" -DBOARD_TEST_CH=75 -DBOARD_R_CAP=x9 \
  -T "$B/inc/board.ld" "$B/inc/board_wrap.S" -o "$B/out/$n.elf"
"${CROSS}objcopy" -O binary "$B/out/$n.elf" "$B/images/$n.bin"
"${CROSS}nm" "$B/out/$n.elf" | awk '$3=="board_rec"{print $1}' | sed 's/^0*//' > "$B/images/$n.rec"
printf '%-10s %8d bytes  sha256 %s  board_rec %s\n' "$n" "$(stat -c %s "$B/images/$n.bin")" "$(sha256sum "$B/images/$n.bin" | cut -c1-16)" "$(cat "$B/images/$n.rec")"
(cd "$B/images" && sha256sum *.bin > SHA256SUMS)
# plain RV only: no custom opcode (0x0b custom-0, 0x2b custom-1, 0x5b custom-2, 0x7b custom-3) in any executable section
python3 - "$B/out/$n.elf" <<'PY'
import struct, sys
b = open(sys.argv[1], 'rb').read(); shoff = struct.unpack_from('<Q', b, 0x28)[0]; es, n = struct.unpack_from('<HH', b, 0x3a); c = 0
for i in range(n):
    _, typ, fl, _, off, size = struct.unpack_from('<IIQQQQ', b, shoff + i * es)
    if typ != 1 or not fl & 4: continue
    p = off
    while p + 2 <= off + size:
        h = b[p] | b[p + 1] << 8
        if h & 3 != 3: p += 2; continue
        if (h & 0x7f) in (0x0b, 0x2b, 0x5b, 0x7b): c += 1
        p += 4
print(f"custom-opcode encodings: {c}"); sys.exit(1 if c else 0)
PY
