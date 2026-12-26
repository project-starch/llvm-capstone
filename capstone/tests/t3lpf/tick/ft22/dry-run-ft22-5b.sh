#!/bin/bash
# dry runs of orch-ft22.sh for PREREG-board-pl.md Amendment 5b (nested lane, 2026-12-27), as run-dry-5a.sh, one per board.
# D9:  board 1, TAG0 b42c8c644, PR = de734be65666, twin unit and delta passed to the reader -> READ, flash-back, exit 0.
# D10: board 2, TAG0 14f2ef81a, the same -> READ, flash-back to 14f2ef81a, exit 0.
# D11: board 2 without DRY_FTR_ARGS -> NO READING, flash-back, exit 3.
H=<hdd>/capstone; O=$H/nested/t3lpf/ft22read; D=$O/dry; RR=<repo>
C="FAKE_LINES=1000000 DRY_RS=$H/b5b2linux/dry/fake CAPSTONE_TMP_ROOT=/tmp/capstone CAPSTONE_HDD=$H CAPSTONE_SYNTH=<hdd>/synth DRY=1 DRY_DIR=$D/con PRED_DONE=$D/pred.done VKC_GROUPS=ft22 ARM=F CAPSTONE_REPO_ROOT=$RR PR=de734be65666"
cd $O
env $C BRD=1 TAG0=b42c8c644 DRY_FTR_ARGS="--icount-shift 7 --expect-delta 78125" bash $O/orch-ft22.sh $D/D9 > $D/D9.stdout 2>&1; echo "D9 rc=$?"
env $C BRD=2 TAG0=14f2ef81a DRY_FTR_ARGS="--icount-shift 7 --expect-delta 78125" bash $O/orch-ft22.sh $D/D10 > $D/D10.stdout 2>&1; echo "D10 rc=$?"
env $C BRD=2 TAG0=14f2ef81a bash $O/orch-ft22.sh $D/D11 > $D/D11.stdout 2>&1; echo "D11 rc=$?"
echo DRY-DONE
