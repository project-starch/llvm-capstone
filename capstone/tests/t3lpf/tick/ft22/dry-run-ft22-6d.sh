#!/bin/bash
# dry runs for PREREG-board-pl.md Amendment 6d (nested lane, 2026-12-28), PR = 7147fdbec971, twin consoles with the twin unit.
# D19/D20/D21: orch-ft22b.sh on boards 1, 2, 3 -> READ, flash-back to the board's fallback, exit 0.
# D22/D23: orch-ft22.sh on boards 1, 2 -> READ, flash-back, exit 0.
H=<hdd>/capstone; O=$H/nested/t3lpf/ft22read; D=$O/dry; RR=<home>/dev/llvm-capstone
C="FAKE_LINES=1000000 DRY_RS=$H/b5b2linux/dry/fake CAPSTONE_TMP_ROOT=/tmp/capstone CAPSTONE_HDD=$H CAPSTONE_SYNTH=<hdd>/synth DRY=1 DRY_DIR=$D/con PRED_DONE=$D/pred.done ARM=F CAPSTONE_REPO_ROOT=$RR PR=7147fdbec971"
A="--icount-shift 7 --expect-delta 78125"
cd $O
env $C VKC_GROUPS=ft22B BRD=1 TAG0=b42c8c644 DRY_FTR_ARGS="$A" bash $O/orch-ft22b.sh $D/D19 > $D/D19.stdout 2>&1; echo "D19 rc=$?"
env $C VKC_GROUPS=ft22B BRD=2 TAG0=14f2ef81a DRY_FTR_ARGS="$A" bash $O/orch-ft22b.sh $D/D20 > $D/D20.stdout 2>&1; echo "D20 rc=$?"
env $C VKC_GROUPS=ft22B BRD=3 TAG0=8db8f9cda DRY_FTR_ARGS="$A" bash $O/orch-ft22b.sh $D/D21 > $D/D21.stdout 2>&1; echo "D21 rc=$?"
env $C VKC_GROUPS=ft22 BRD=1 TAG0=b42c8c644 DRY_FTR_ARGS="$A" bash $O/orch-ft22.sh $D/D22 > $D/D22.stdout 2>&1; echo "D22 rc=$?"
env $C VKC_GROUPS=ft22 BRD=2 TAG0=14f2ef81a DRY_FTR_ARGS="$A" bash $O/orch-ft22.sh $D/D23 > $D/D23.stdout 2>&1; echo "D23 rc=$?"
echo DRY-DONE
