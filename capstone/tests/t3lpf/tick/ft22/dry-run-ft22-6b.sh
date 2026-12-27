#!/bin/bash
# dry runs of orch-ft22b.sh for PREREG-board-pl.md Amendment 6b (nested lane, 2026-12-27), as run-dry-6a.sh, one per board.
# D15: board 1, TAG0 b42c8c644, PR = 3d7fe714d4cc, ft22B's twin console with the twin unit -> READ, flash-back, exit 0.
# D16: board 2, TAG0 14f2ef81a, the same -> READ, flash-back to 14f2ef81a, exit 0.
H=<hdd>/capstone; O=$H/nested/t3lpf/ft22read; D=$O/dry; RR=<home>/dev/llvm-capstone
C="FAKE_LINES=1000000 DRY_RS=$H/b5b2linux/dry/fake CAPSTONE_TMP_ROOT=/tmp/capstone CAPSTONE_HDD=$H CAPSTONE_SYNTH=<hdd>/synth DRY=1 PRED_DONE=$D/pred.done VKC_GROUPS=ft22B ARM=F CAPSTONE_REPO_ROOT=$RR PR=3d7fe714d4cc DRY_DIR=$D/con"
cd $O
env $C BRD=1 TAG0=b42c8c644 DRY_FTR_ARGS="--icount-shift 7 --expect-delta 78125" bash $O/orch-ft22b.sh $D/D15 > $D/D15.stdout 2>&1; echo "D15 rc=$?"
env $C BRD=2 TAG0=14f2ef81a DRY_FTR_ARGS="--icount-shift 7 --expect-delta 78125" bash $O/orch-ft22b.sh $D/D16 > $D/D16.stdout 2>&1; echo "D16 rc=$?"
echo DRY-DONE
