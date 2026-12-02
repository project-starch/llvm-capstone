#!/bin/bash
# The experiment bitstream's board kit (crevoke-sstc-exp eb0eed044): the Sstc check as a bare M-mode image. The CREVOKE
# cost images are crevcost-bare-2026-11-28's own, used unchanged from that kit's images/ (their sha256 in PREREG.md).
# tests/sstc-board.S is eb0eed044's verif/tests/custom/capstone/sstc.S with the board recorder included and the verdict
# recorded (make-sstc-board edits, shown in its header); inc/ is crevcost-bare-2026-11-28's, byte-identical.
# BOARD_R_CAP: the recorder's base, a register the test never names (x16).
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd); L=$B/../sup-bare-2026-10-03-ladder
CROSS=${CAPSTONE_RV_CROSS:-riscv64-unknown-elf-}
mkdir -p "$B/out" "$B/images"
build() {   # name test-file id-char base-reg [extra -D]
  local n=$1 f=$2 ch=$3 r=$4; shift 4
  "${CROSS}gcc" -march=rv64gc_zicsr -mabi=lp64 -mcmodel=medany -static -nostdlib -nostartfiles \
    -I"$B/inc" -I"$B/tests" -I"$L/env/macros" -I"$L/env/p" \
    -DBOARD_TEST_FILE="\"$f\"" -DBOARD_TEST_CH=$ch -DBOARD_R_CAP=$r -DCAP_MINT_CSMINT "$@" \
    -T "$B/inc/board.ld" "$B/inc/board_wrap.S" -o "$B/out/$n.elf"
  "${CROSS}objcopy" -O binary "$B/out/$n.elf" "$B/images/$n.bin"
  "${CROSS}nm" "$B/out/$n.elf" | awk '$3=="board_rec"{print $1}' | sed 's/^0*//' > "$B/images/$n.rec"
  printf '%-22s %8d bytes  sha256 %s  board_rec %s\n' "$n" "$(stat -c %s "$B/images/$n.bin")" "$(sha256sum "$B/images/$n.bin" | cut -c1-16)" "$(cat "$B/images/$n.rec")"
}
build sstc-board sstc-board.S 83 x16
# The functional gates on silicon (runtime's request, 2026-12-01: the gate's sublet_life LUT -729 is unexplained, so
# the session checks the CREVOKE path's function before any cost reading). tests/b5b2-crevcost.S and
# tests/b5b2-crevwin.S are eb0eed044's, byte-identical (git show); the flags are testlist_b5b2.yaml's at eb0eed044, the
# ones its sim gate graded. BOARD_R_CAP x4 (pick-regs.py, both tests).
build crevx1 b5b2-crevcost.S 84 x4 -DCC_N=200 -DCC_CORRUPT=1    # corrupt next pointers, contiguous: detection (29)
build crevx2 b5b2-crevcost.S 85 x4 -DCC_N=200 -DCC_CORRUPT=2
build crevx3 b5b2-crevcost.S 86 x4 -DCC_N=200 -DCC_CORRUPT=3
build crevx4 b5b2-crevcost.S 87 x4 -DCC_N=200 -DCC_CORRUPT=4    # the corruption past the run: no detection
build crevwin-w0 b5b2-crevwin.S 88 x4 -DCW_ARM=0 -DCW_K=16      # the window between a PARTIAL stop and its restart
build crevwin-w1 b5b2-crevwin.S 89 x4 -DCW_ARM=1 -DCW_K=16
build crevwin-w2 b5b2-crevwin.S 90 x4 -DCW_ARM=2 -DCW_K=16
build crevwin-w4 b5b2-crevwin.S 91 x4 -DCW_ARM=4 -DCW_K=16
build crevwin-w7 b5b2-crevwin.S 92 x4 -DCW_ARM=7 -DCW_K=16
(cd "$B/images" && sha256sum *.bin > SHA256SUMS)
