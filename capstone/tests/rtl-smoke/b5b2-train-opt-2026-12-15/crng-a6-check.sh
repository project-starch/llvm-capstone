#!/bin/bash
# Amendment 6 check: apply strip-crng.py to EVERY capture of this campaign (all arms, all sessions) and regrade each
# with the unchanged binding grader the orchestrator used (same file, same stage name, same stage root). Prints one row
# per capture: removed lines, binding reading, reading after the strip, SAME/DIFF, and whether the stripped capture is
# byte-identical to the original. Outputs go to $CAPSTONE_HDD/vkc/run/crng-a6/<capture dir>/.
set -u; H=${CAPSTONE_HDD:?}; K=$(cd "$(dirname "$0")" && pwd); RUN=$H/vkc/run; OUT=$RUN/crng-a6; mkdir -p $OUT
G=$H/b5b2linux/grade-spec-chain-v2.py GP=$H/b5b2linux/grade-spec-chain-v2-plain.py
for p in "$G b976d2884c8c42d5" "$GP 15847123c9ca5236"; do set -- $p; [ "$(sha256sum $1 | cut -c1-16)" = $2 ] || { echo "grader $1 is not $2"; exit 2; }; done
echo "strip-crng.py sha256 $(sha256sum $K/strip-crng.py | cut -c1-16); graders b976d2884c8c42d5 (Full, +Spatial), 15847123c9ca5236 (Plain)"
val() { python3 -I -c "
import re,sys; t=open(sys.argv[1],errors='replace').read(); ok=re.search(r'^B5B2-SPECCHAIN C=ok \S+=PASS done=yes$',t,re.M)
r=[float(x) for x in re.findall(r'^\s*run\d+: rc 0 ([0-9.]+) s',t,re.M)]; print('%.2f'%sum(r) if ok and r else 'NO-READING')" "$1"; }
n=0; bad=0
for d in $(cd $RUN && ls -d b[123]-T[FSP]-lbm-20261215-01-* b[123]-T[FSP]-a[2-9]-2026121[68]-0[0-9]-* 2>/dev/null); do
  [ -d $RUN/$d ] && [ -f $RUN/$d/uart.txt ] && [ -f $RUN/$d.grade.txt ] || continue
  img=${d#*-[0-9][0-9]-}; arm=${img%%-*}; stn=${img#*-}; stn=${stn%-ir}
  if [ $arm = PLM ]; then GG=$GP ST=PLM-$stn; else GG=$G ST=B5TL1-$stn; fi
  ROOT=$H/trainlb/stage-root; case $stn in *-red) ROOT=$H/trainlb/stage-red;; esac
  o=$OUT/$d; rm -rf $o; mkdir -p $o/g
  rm=$(python3 -I $K/strip-crng.py $RUN/$d/uart.txt $o/uart.txt) || { echo "$d STRIP FAILED: $rm"; bad=1; continue; }
  CAPSTONE_HDD=$H SPEC_STAGE_ROOT=$ROOT python3 -I $GG $o/uart.txt $o/g $ST > $o/grade.txt 2>&1
  old=$(val $RUN/$d.grade.txt); new=$(val $o/grade.txt); cmp -s $RUN/$d/uart.txt $o/uart.txt && id=identical || id=differs
  [ "$old" = "$new" ] && s=SAME || s=DIFF
  echo "$d | $rm | binding $old | after $new | $s | capture $id"; n=$((n+1))
done
echo "captures: $n"; [ $n -gt 0 ] || { echo "no captures found under $RUN: an error, not a clean result"; exit 3; }; exit $bad
