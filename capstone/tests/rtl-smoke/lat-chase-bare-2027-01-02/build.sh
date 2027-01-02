#!/bin/bash
# lat-chase bare kit: the D$ miss latency per arm. lat-plain runs on Full and Plain (plain RV64, no custom opcode);
# lat-guardctl is the chain guard's positive control. sublet-life is the Full known-good control
# (tag-burst-bare-2026-12-04's, byte-identical). inc/ is tag-burst-bare-2026-12-04's.
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd); L=${SUP_LADDER:-$B/../sup-bare-2026-10-03-ladder}
CROSS=${CAPSTONE_RV_CROSS:-riscv64-unknown-elf-}
mkdir -p "$B/out" "$B/images"
build() {   # name test-file id-char base-reg [extra -D]
  local n=$1 f=$2 ch=$3 r=$4; shift 4
  "${CROSS}gcc" -march=rv64gc -mabi=lp64 -mcmodel=medany -static -nostdlib -nostartfiles \
    -I"$B/inc" -I"$B/tests" -I"$L/env/macros" -I"$L/env/p" \
    -DBOARD_TEST_FILE="\"$f\"" -DBOARD_TEST_CH=$ch -DBOARD_R_CAP=$r "$@" \
    -T "$B/inc/board.ld" "$B/inc/board_wrap.S" -o "$B/out/$n.elf"
  "${CROSS}objcopy" -O binary "$B/out/$n.elf" "$B/images/$n.bin"
  "${CROSS}nm" "$B/out/$n.elf" | awk '$3=="board_rec"{print $1}' | sed 's/^0*//' > "$B/images/$n.rec"
  printf '%-14s %8d bytes  sha256 %s  board_rec %s\n' "$n" "$(stat -c %s "$B/images/$n.bin")" "$(sha256sum "$B/images/$n.bin" | cut -c1-16)" "$(cat "$B/images/$n.rec")"
}
build sublet-life  sublet-life.S  65 x8 -DCAP_MINT_CSMINT     # the Full known-good control
build lat-plain    lat-chase.S    76 x19                       # both arms
# lat-marked (-DMARK=1) is withdrawn: its CSMINT trapped in simulation and it marked nothing (PREREG.md). A rebuilt
# image comes with its own pre-registration.
build lat-guardctl lat-chase.S    71 x9                        # CONTROL: the original bug (recorder base x9 = s1, the region base); the chain guard must fire
(cd "$B/images" && sha256sum *.bin > SHA256SUMS)
# lat-plain must hold no custom opcode (0x0b, 0x2b, 0x5b, 0x7b) in an executable section: it runs on Plain
python3 - "$B/out/lat-plain.elf" <<'PY'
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
print(f"lat-plain custom-opcode encodings: {c}"); sys.exit(1 if c else 0)
PY
