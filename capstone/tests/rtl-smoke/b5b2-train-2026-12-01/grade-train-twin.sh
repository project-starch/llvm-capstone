#!/usr/bin/env bash
# grade-train-twin.sh: grade every twin boot of twin-train.sh (runtime lane, 2026-12-01) with the board's own graders:
# grade-spec-chain-v2.py for CF and CS, grade-spec-chain-v2-plain.py for PLM, SPEC_STAGE_ROOT = trainlb/stage-root.
# Per boot: the grader's exit, its stage line, the memory line, and every OOM or kill line in the capture (a twin that
# ran out of its 962 MiB shows one of them). A boot with no log is listed as NO LOG, never skipped.
main() {
H=${CAPSTONE_HDD:?}; G=$H/trainlb; X=$H/b5b2linux; O=$G/twin-grade
mkdir -p $O
for p in CF CS PLM; do
  for d in $G/img/$p-*/; do
    s=$(basename $d); s=${s#$p-}
    case $p in
      CF|CS) log=$H/trapk/run-trn-$p-$s/boot.log; gr=$X/grade-spec-chain-v2.py; st=B5TL1-$s;;
      PLM) log=$G/twin/PLM-$s/boot.log; gr=$X/grade-spec-chain-v2-plain.py; st=PLM-$s;;
    esac
    [ -f $log ] || { echo "$p $s NO LOG"; continue; }
    rm -rf $O/$p-$s
    SPEC_STAGE_ROOT=$G/stage-root python3 $gr $log $O/$p-$s $st > $O/$p-$s.txt 2>&1
    rc=$?
    oom=$(grep -a -c -E 'Out of memory|oom-kill|oom_reaper|Killed process|watchdog killed' $log)
    echo "$p $s grader rc=$rc oom/kill lines=$oom | $(grep -a -m1 -E '^S ' $O/$p-$s.txt | cut -c1-120) | $(grep -a -m1 -E 'specdiff|READ ' $O/$p-$s.txt | sed 's/^ *//' | cut -c1-140)"
  done
done
}
main "$@"; exit
