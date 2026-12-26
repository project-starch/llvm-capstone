#!/bin/bash
# dry runs of orch-ft22.sh for PREREG-board-pl.md Amendment 5a (nested lane, 2026-12-27), as run-dry.sh for Amendment 5.
# D7: PR = 9a04b97b92a5 (Amendment 5a), twin unit and delta passed to the reader -> READ, flash-back, exit 0.
# D8: the same PR without DRY_FTR_ARGS -> NO READING, flash-back, exit 3.
H=<hdd>/capstone; O=$H/nested/t3lpf/ft22read; D=$O/dry; RR=<repo>
C="FAKE_LINES=1000000 DRY_RS=$H/b5b2linux/dry/fake CAPSTONE_TMP_ROOT=/tmp/capstone CAPSTONE_HDD=$H CAPSTONE_SYNTH=<hdd>/synth DRY=1 DRY_DIR=$D/con BRD=1 TAG0=b42c8c644 PRED_DONE=$D/pred.done VKC_GROUPS=ft22 ARM=F"
cd $O
env $C CAPSTONE_REPO_ROOT=$RR PR=9a04b97b92a5 DRY_FTR_ARGS="--icount-shift 7 --expect-delta 78125" bash $O/orch-ft22.sh $D/D7 > $D/D7.stdout 2>&1; echo "D7 rc=$?"
env $C CAPSTONE_REPO_ROOT=$RR PR=9a04b97b92a5 bash $O/orch-ft22.sh $D/D8 > $D/D8.stdout 2>&1; echo "D8 rc=$?"
echo DRY-DONE
