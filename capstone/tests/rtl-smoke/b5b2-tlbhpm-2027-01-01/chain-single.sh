#!/bin/bash
# chain-single.sh OBBASE GROUP... (runtime lane, 2027-01-01): one orch-tlb.sh session per group, each with its own flash and flash back, in
# order; stops at the first session that does not end rc 0 (ISSUES I-17/I-19: a rerun that also fails stops the board). env as orch-tlb.sh.
main() {
  set -u; local B=${1:?OBBASE} g r; shift; local C=$B.chain.txt; [ -e $C ] && { echo "$C exists"; exit 2; }
  for g in "$@"; do
    echo "$(date -u +%FT%TZ) $g: start" >> $C
    VKC_GROUPS=$g bash ${CAPSTONE_HDD:?}/tlbhpm/orch-tlb.sh $B-$g; r=$?
    echo "$(date -u +%FT%TZ) $g: rc=$r" >> $C
    [ $r = 0 ] || { echo "$(date -u +%FT%TZ) CHAIN STOP at $g (rc=$r); no further boot" >> $C; exit 1; }
  done
  echo "$(date -u +%FT%TZ) CHAIN END" >> $C
}
main "$@"; exit
