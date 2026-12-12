#!/bin/bash
# arm-vkc.sh (runtime lane, 2026-12-11): arm the VC4K-C sessions head-first on boards 1-3, then re-arm the kf2 and lpd
# sessions they displaced under their original output names (their waiter files were moved to */run/rearmed/).
set -u; H=${CAPSTONE_HDD:?}; V=$H/vkc; TS=${VKC_TS:-$(date -u +%Y%m%dT%H%M)}
COMMON="CAPSTONE_TMP_ROOT=/tmp/capstone CAPSTONE_HDD=$H CAPSTONE_REPO_ROOT=${CAPSTONE_REPO_ROOT:?} CAPSTONE_SYNTH=${CAPSTONE_SYNTH:?}"
PR=7dcfe322c755 G1="g4mk ft gtr g1b g2i" G2="x264"
arm() {  # arm BRD TAG0 PRED_DONE NAME ARM GROUPS (no command substitution: a child would hold its pipe open)
  local ob=$V/run/b$1-$4-$TS
  [ -e $ob.orch.txt ] && { echo "$ob already armed"; return 0; }
  (cd $V && setsid nohup env $COMMON BRD=$1 ARM=$5 VKC_GROUPS="$6" PR=$PR PRED_DONE=$3 TAG0=$2 bash orch-vkc.sh $ob > $ob.stdout 2>&1 < /dev/null &) ; }
declare -A T0=([1]=b42c8c644 [2]=14f2ef81a [3]=8db8f9cda)
declare -A P0=([1]=$H/vc4kab/run/gtr-b1-20261210T1315.done [2]=$H/lp64dkit/run/b2-p1-CS.done [3]=$H/vc4kab/run/b3-AB-20261210T0820.done)
declare -A ORD=([1]="F1:F:1 P1:P:1 Fx:F:2 Px:P:2" [3]="F1:F:1 P1:P:1 Fx:F:2 Px:P:2" [2]="P1:P:1 F1:F:1 Px:P:2 Fx:F:2")
declare -A LAST
for b in 1 3 2; do prev=${P0[$b]}
  for s in ${ORD[$b]}; do IFS=: read nm a ph <<< "$s"; g=$G1; [ $ph = 2 ] && g=$G2
    arm $b ${T0[$b]} $prev $nm $a "$g"; prev=$V/run/b$b-$nm-$TS.done; done
  LAST[$b]=$prev; done
sleep 3
# the displaced sessions, re-armed behind VC4K-C with their recorded environments
(cd $H/kfast2 && setsid nohup env $COMMON BRD=1 ORDER=AB PR=e32472d55289 PRED_DONE=${LAST[1]} TAG0=b42c8c644 bash orch-kf2.sh $H/kfast2/run/b1-AB-20261210T1315 > $H/kfast2/run/b1-AB-20261210T1315.stdout 2>&1 < /dev/null &)
(cd $H/lp64dkit && setsid nohup env $COMMON BRD=1 ARM=CF PR=4d3434cd4f76 PRED_DONE=$H/kfast2/run/b1-AB-20261210T1315.done TAG0=b42c8c644 bash orch-lpd.sh $H/lp64dkit/run/b1-p1-CF > $H/lp64dkit/run/b1-p1-CF.stdout 2>&1 < /dev/null &)
(cd $H/lp64dkit && setsid nohup env $COMMON BRD=1 ARM=CF PR=4d3434cd4f76 PRED_DONE=$H/lp64dkit/run/b1-p1-CF.done TAG0=b42c8c644 bash orch-lpd.sh $H/lp64dkit/run/b1-p2-CF > $H/lp64dkit/run/b1-p2-CF.stdout 2>&1 < /dev/null &)
(cd $H/lp64dkit && setsid nohup env $COMMON BRD=3 ARM=CF PR=4d3434cd4f76 PRED_DONE=${LAST[3]} TAG0=8db8f9cda bash orch-lpd.sh $H/lp64dkit/run/b3-p1-CF > $H/lp64dkit/run/b3-p1-CF.stdout 2>&1 < /dev/null &)
(cd $H/lp64dkit && setsid nohup env $COMMON BRD=3 ARM=CS PR=4d3434cd4f76 PRED_DONE=$H/lp64dkit/run/b3-p1-CF.done TAG0=8db8f9cda bash orch-lpd.sh $H/lp64dkit/run/b3-p2-CS > $H/lp64dkit/run/b3-p2-CS.stdout 2>&1 < /dev/null &)
(cd $H/lp64dkit && setsid nohup env $COMMON BRD=2 ARM=CS PR=4d3434cd4f76 PRED_DONE=${LAST[2]} TAG0=14f2ef81a bash orch-lpd.sh $H/lp64dkit/run/b2-p2-CS > $H/lp64dkit/run/b2-p2-CS.stdout 2>&1 < /dev/null &)
sleep 4
for f in $V/run/b?-*-$TS.orch.txt $H/kfast2/run/b1-AB-20261210T1315.orch.txt $H/lp64dkit/run/b[123]-p[12]-C?.orch.txt; do
  echo "$(basename $f .orch.txt): $(grep -o 'waits for .*' $f | head -1)"; done
