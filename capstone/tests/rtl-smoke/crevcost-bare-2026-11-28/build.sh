#!/bin/bash
# The cost of CREVOKE on Line B's final core (b42c8c644): bare M-mode images of b5b2-crevcost.S at 1k (simulated, the
# wrapper path's check), 100k and 450k records, contiguous and scattered, without and with the 100 Hz M timer. No
# custom-3 encoding anywhere; the test mints through CSMINT and records through plain M stores (inc/, crevoke4b's,
# byte-identical). tests/b5b2-crevcost.S is capstone-ariane b5b2-crevcost 9c8cff3c2's (checked equal to VP_SRC when given);
# tests/sublet-life.S is crevoke4b's control, unchanged. tests/csmint*.S are capstone-ariane b42c8c644's.
# BOARD_R_CAP: the recorder's base, a register the test never names (pick-regs.py: x4).
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd); L=$B/../sup-bare-2026-10-03-ladder
CROSS=${CAPSTONE_RV_CROSS:-riscv64-unknown-elf-}
if [ -n "${VP_SRC:-}" ]; then for f in b5b2-crevcost csmint-vm csmint-pmp; do cmp "$VP_SRC/$f.S" "$B/tests/$f.S" || { echo "tests/$f.S differs from $VP_SRC"; exit 1; }; done; fi
mkdir -p "$B/out" "$B/images"
build() {   # name test-file id-char base-reg [extra -D]
  local n=$1 f=$2 ch=$3 r=$4; shift 4
  "${CROSS}gcc" -march=rv64gc -mabi=lp64 -mcmodel=medany -static -nostdlib -nostartfiles \
    -I"$B/inc" -I"$B/tests" -I"$L/env/macros" -I"$L/env/p" \
    -DBOARD_TEST_FILE="\"$f\"" -DBOARD_TEST_CH=$ch -DBOARD_R_CAP=$r -DCAP_MINT_CSMINT "$@" \
    -T "$B/inc/board.ld" "$B/inc/board_wrap.S" -o "$B/out/$n.elf"
  "${CROSS}objcopy" -O binary "$B/out/$n.elf" "$B/images/$n.bin"
  "${CROSS}nm" "$B/out/$n.elf" | awk '$3=="board_rec"{print $1}' | sed 's/^0*//' > "$B/images/$n.rec"
  printf '%-22s %8d bytes  sha256 %s  board_rec %s\n' "$n" "$(stat -c %s "$B/images/$n.bin")" "$(sha256sum "$B/images/$n.bin" | cut -c1-16)" "$(cat "$B/images/$n.rec")"
}
build sublet-life      sublet-life.S    65 x8                                  # the known-good control
build crevcost-c1k     b5b2-crevcost.S  66 x4 -DCC_N=1000                      # contiguous, the simulated size
build crevcost-s1k     b5b2-crevcost.S  67 x4 -DCC_N=1000 -DCC_SCAT            # scattered, the simulated size
build crevcost-c100k   b5b2-crevcost.S  68 x4 -DCC_N=100000                    # the paper's 100,000
build crevcost-s100k   b5b2-crevcost.S  69 x4 -DCC_N=100000 -DCC_SCAT
build crevcost-c100k-t b5b2-crevcost.S  70 x4 -DCC_N=100000 -DCC_TIMER         # with the 100 Hz M timer (TICK 125000)
build crevcost-s100k-t b5b2-crevcost.S  71 x4 -DCC_N=100000 -DCC_SCAT -DCC_TIMER
build crevcost-c450k   b5b2-crevcost.S  72 x4 -DCC_N=450000                    # the paper's 450,000
build crevcost-s450k   b5b2-crevcost.S  73 x4 -DCC_N=450000 -DCC_SCAT
build crevcost-c450k-t b5b2-crevcost.S  74 x4 -DCC_N=450000 -DCC_TIMER
build crevcost-s450k-t b5b2-crevcost.S  75 x4 -DCC_N=450000 -DCC_SCAT -DCC_TIMER
# CSMINT on the final seal (the csmint-bare-2026-11-23 kit's tests at b42c8c644, rebuilt with this wrapper: that kit's
# wrapper records through custom-3 CAPCREATE/CAPPRINT, illegal since B5b-2 step 9, and its images record nothing here)
# csmint.S is not built: at b42c8c644 it is a LEGACY SCAFFOLD (its header, :37-38: the custom-3 debug family, no CSMINT
# variant, in no bare kit), so its 18 physical-pool arms have no Line B silicon form.
build csmint-vm        csmint-vm.S      77 x16                                 # S under Sv39: page faults
build csmint-vm-nc     csmint-vm.S      78 x16 -DCM_NONCANON                   # ... non-canonical descriptor and slot
build csmint-pmp       csmint-pmp.S     79 x16                                 # R-79's PMP arms, CSMINT's probe on an R-only page
(cd "$B/images" && sha256sum *.bin > SHA256SUMS)
for e in "$B"/out/*.elf; do
  c=$(python3 - "$e" <<'PY'
import struct, sys
b = open(sys.argv[1], 'rb').read(); shoff = struct.unpack_from('<Q', b, 0x28)[0]; es, n = struct.unpack_from('<HH', b, 0x3a); c = 0
for i in range(n):
    _, typ, fl, _, off, size = struct.unpack_from('<IIQQQQ', b, shoff + i * es)
    if typ != 1 or not fl & 4: continue
    p = off
    while p + 2 <= off + size:
        h = b[p] | b[p + 1] << 8
        if h & 3 != 3: p += 2; continue
        if (h & 0x7f) == 0x7b: c += 1
        p += 4
print(c)
PY
)
  [ "$c" = "0" ] || { echo "CUSTOM-3 IN $(basename $e): $c, expected 0"; exit 1; }
done
echo "custom-3 encodings: every image 0"
