#!/usr/bin/env bash
# build-agp.sh (runtime lane, 2026-12-09): lp64d copies of the nb campaign's AGP kit images (g4mk, g2i, gtr, g1b; CF and CS).
# Each overlay is c4/agpkit/ovl-<g> with only bin/native/*_base.native replaced by perf/cclever/arms/LP64D/exes/<e>.strip.dom
# (compiler lane's lp64d natives, recipe b = B5TL1D1G's), every other file checked equal; relinked exactly as agpkit/build.sh
# relinks: CF by trapk/fpga-final, CS by trapk/fpga-final-spatial, FW_FAST_RDTIME=y.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} U=${CAPSTONE_HDD:?}/lp64dkit E=${CAPSTONE_HDD:?}/perf/cclever/arms/LP64D/exes
  for g in g4mk g2i gtr g1b; do
    local s=$H/c4/agpkit/ovl-$g o=$U/ovl-$g
    rm -rf $o; cp -a $s $o
    for n in $o/stages/*/stage/bin/native/*_base.native; do cp $E/$(basename $n _base.native).strip.dom $n; done
    python3 - $s $o $E <<'PY' || return 1
import os, sys, hashlib
s, o, E = sys.argv[1:]; h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
same = nat = bad = 0
for root, _, files in os.walk(s):
    for f in files:
        a = os.path.join(root, f); rel = os.path.relpath(a, s); b = os.path.join(o, rel)
        if '/bin/native/' in '/' + rel:
            ok = h(b) == h(os.path.join(E, os.path.basename(rel)[:-len('_base.native')] + '.strip.dom')) and h(a) != h(b); nat += 1
        else:
            ok = os.path.islink(a) or h(a) == h(b); same += 1
        if not ok: bad += 1; print('MISMATCH', rel)
print(f'{o}: {same} files equal to the AGP overlay, {nat} natives replaced by LP64D, {bad} mismatches')
sys.exit(1 if bad or not nat else 0)
PY
    for a in CF:fpga-final CS:fpga-final-spatial; do
      local p=${a%%:*} tree=${a##*:}
      FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $H/trapk/$tree/make-payload.sh $o $U/$p-LPD-$g > $U/$p-LPD-$g.make.log 2>&1
      echo "$p-LPD-$g rc=$? $(tail -1 $U/$p-LPD-$g.make.log)"
    done
  done
  echo BUILD-AGP-END
}
main "$@"; exit
