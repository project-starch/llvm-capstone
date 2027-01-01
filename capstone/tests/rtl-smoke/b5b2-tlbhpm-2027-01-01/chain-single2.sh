#!/bin/bash
# chain-single2.sh OBBASE GROUP... (runtime lane, 2027-01-02): chain-single.sh on orch-diag2.sh: one session per group, each from the board's
# fallback bitstream, so each one really flashes. A session that ends rc 3 (it booted, an output did not PASS: the LFC crash) does not stop the
# chain; rc 1 (a stop, a failed start twice) does.
main() {
  set -u; local B=${1:?OBBASE} g r n=0; shift; local C=$B.chain.txt; [ -e $C ] && { echo "$C exists"; exit 2; }
  for g in "$@"; do
    n=$((n+1)); echo "$(date -u +%FT%TZ) $n $g: start" >> $C
    VKC_GROUPS=$g bash ${CAPSTONE_HDD:?}/tlbhpm/orch-diag2.sh $B-$n-$g; r=$?
    echo "$(date -u +%FT%TZ) $n $g: rc=$r" >> $C
    [ $r = 0 ] || [ $r = 3 ] || { echo "$(date -u +%FT%TZ) CHAIN STOP at $n $g (rc=$r); no further boot" >> $C; exit 1; }
  done
  echo "$(date -u +%FT%TZ) CHAIN END" >> $C
}
main "$@"; exit
