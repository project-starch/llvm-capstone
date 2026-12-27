#!/bin/bash
# dry runs of orch-ft22b.sh for PREREG-board-pl.md Amendment 6c (nested lane, 2026-12-28), as run-dry-6b.sh.
# D17: board 3, TAG0 8db8f9cda, PR = 59c42e307d45, ft22B's twin console with the twin unit -> READ, flash-back to 8db8f9cda, exit 0.
# D18: board 3, the same PR, the lost board-3 ft22B capture as the console, no twin args -> NO READING on the CRC failure, exit 3.
H=<hdd>/capstone; O=$H/nested/t3lpf/ft22read; D=$O/dry; RR=<home>/dev/llvm-capstone
C="FAKE_LINES=1000000 DRY_RS=$H/b5b2linux/dry/fake CAPSTONE_TMP_ROOT=/tmp/capstone CAPSTONE_HDD=$H CAPSTONE_SYNTH=<hdd>/synth DRY=1 PRED_DONE=$D/pred.done VKC_GROUPS=ft22B ARM=F CAPSTONE_REPO_ROOT=$RR PR=59c42e307d45 BRD=3 TAG0=8db8f9cda"
cd $O
env $C DRY_DIR=$D/con DRY_FTR_ARGS="--icount-shift 7 --expect-delta 78125" bash $O/orch-ft22b.sh $D/D17 > $D/D17.stdout 2>&1; echo "D17 rc=$?"
env $C DRY_DIR=$D/con18 bash $O/orch-ft22b.sh $D/D18 > $D/D18.stdout 2>&1; echo "D18 rc=$?"
echo DRY-DONE
