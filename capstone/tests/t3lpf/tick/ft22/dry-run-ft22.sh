#!/bin/bash
# dry runs of orch-ft22.sh for PREREG-board-pl.md Amendment 5 (nested lane, 2026-12-26). Board calls stubbed (flash,
# book, runner); the console is the row twin's boot.log (tktwin/ft22-on); preflight, graders, gates and the reader run.
# D1: the twin unit and delta passed to the reader -> READ, flash-back, exit 0.
# D2: no DRY_FTR_ARGS, so the reader applies the board unit and delta to a twin console -> NO READING, flash-back, exit 3.
# D3: PR = 96d77029524d (before Amendment 5) -> STOP before any flash, exit 1.
# D4: PR = a scratch commit whose image row carries the memory twin's sha16 -> STOP before any flash, exit 1.
# D5: PR = a scratch commit whose ft-tick-read.py row carries another sha16 -> STOP before any flash, exit 1.
H=<hdd>/capstone; O=$H/nested/t3lpf/ft22read; D=$O/dry; RR=<repo>
C="FAKE_LINES=1000000 DRY_RS=$H/b5b2linux/dry/fake CAPSTONE_TMP_ROOT=/tmp/capstone CAPSTONE_HDD=$H CAPSTONE_SYNTH=<hdd>/synth DRY=1 DRY_DIR=$D/con BRD=1 TAG0=b42c8c644 PRED_DONE=$D/pred.done VKC_GROUPS=ft22 ARM=F"
cd $O
env $C CAPSTONE_REPO_ROOT=$RR PR=${PR:?} DRY_FTR_ARGS="--icount-shift 7 --expect-delta 78125" bash $O/orch-ft22.sh $D/D1 > $D/D1.stdout 2>&1; echo "D1 rc=$?"
env $C CAPSTONE_REPO_ROOT=$RR PR=$PR bash $O/orch-ft22.sh $D/D2 > $D/D2.stdout 2>&1; echo "D2 rc=$?"
env $C CAPSTONE_REPO_ROOT=$RR PR=96d77029524d bash $O/orch-ft22.sh $D/D3 > $D/D3.stdout 2>&1; echo "D3 rc=$?"
env $C CAPSTONE_REPO_ROOT=$D/r4 DRY_BRANCH=dry-d4 PR=dry-d4 bash $O/orch-ft22.sh $D/D4 > $D/D4.stdout 2>&1; echo "D4 rc=$?"
env $C CAPSTONE_REPO_ROOT=$D/r4 DRY_BRANCH=dry-d5 PR=dry-d5 bash $O/orch-ft22.sh $D/D5 > $D/D5.stdout 2>&1; echo "D5 rc=$?"
echo DRY-DONE
