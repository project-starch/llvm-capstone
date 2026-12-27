#!/bin/bash
# dry runs of orch-ft22b.sh for PREREG-board-pl.md Amendment 6a (nested lane, 2026-12-27), as run-dry-5b.sh.
# D12: board 3, TAG0 8db8f9cda, PR = fb942992b7c6, ft22B's twin console, twin unit and delta passed to the reader
#      -> READ, flash-back to 8db8f9cda, exit 0.
# D13: the same without DRY_FTR_ARGS -> NO READING (ft-tick-read.py refuses the board unit on a twin console), exit 3.
# D14: the same as D12 but the console is ft22's twin (stock first) under the ft22B group -> NO READING, exit 3: the
#      grader or the new heads-first check must refuse it.
H=<hdd>/capstone; O=$H/nested/t3lpf/ft22read; D=$O/dry; RR=<home>/dev/llvm-capstone
C="FAKE_LINES=1000000 DRY_RS=$H/b5b2linux/dry/fake CAPSTONE_TMP_ROOT=/tmp/capstone CAPSTONE_HDD=$H CAPSTONE_SYNTH=<hdd>/synth DRY=1 PRED_DONE=$D/pred.done VKC_GROUPS=ft22B ARM=F CAPSTONE_REPO_ROOT=$RR PR=fb942992b7c6 BRD=3 TAG0=8db8f9cda"
cd $O
env $C DRY_DIR=$D/con DRY_FTR_ARGS="--icount-shift 7 --expect-delta 78125" bash $O/orch-ft22b.sh $D/D12 > $D/D12.stdout 2>&1; echo "D12 rc=$?"
env $C DRY_DIR=$D/con bash $O/orch-ft22b.sh $D/D13 > $D/D13.stdout 2>&1; echo "D13 rc=$?"
env $C DRY_DIR=$D/con14 DRY_FTR_ARGS="--icount-shift 7 --expect-delta 78125" bash $O/orch-ft22b.sh $D/D14 > $D/D14.stdout 2>&1; echo "D14 rc=$?"
echo DRY-DONE
