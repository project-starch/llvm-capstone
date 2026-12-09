#!/usr/bin/env bash
# build-ft-x264.sh (runtime lane, 2026-12-09): lp64d copies of the nb campaign's perlbench full-test and x264w images, each
# by the recipe its nb row used, with only the native replaced (overlays checked equal otherwise):
#   ft Full  = c4/agpft/ovl1/cf (pay-kcf-agp's) + LP64D perlbench, made by c4/agpft/make-payload-ft.sh kcf;
#   ft +Spat = nested/b5b2/fulltest/ovl1/cf (pay-kcs-1's) + LP64DA perlbench, made by nested/b5b2/fulltest/make-payload-ft.sh kcs;
#   x264w    = c4/x264fix/campimg/ovl + c4/lp64d/x264w/LP64DA x264, made by trapk/fpga-final[-spatial]/make-payload.sh.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} U=${CAPSTONE_HDD:?}/lp64dkit
  rep() {  # rep SRC_OVL DST_OVL NATIVE_PATH_IN_OVL NEW_NATIVE
    rm -rf $2; cp -a $1 $2; cp $4 $2/$3
    python3 - $1 $2 $3 $4 <<'PY'
import os, sys, hashlib
s, o, rel, new = sys.argv[1:]; h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
bad = 0; n = 0
for root, _, files in os.walk(s):
    for f in files:
        a = os.path.join(root, f); r = os.path.relpath(a, s); b = os.path.join(o, r); n += 1
        ok = (h(b) == h(new) and h(a) != h(b)) if r == rel else (os.path.islink(a) or h(a) == h(b))
        if not ok: bad += 1; print('MISMATCH', r)
print(f'{o}: {n} files, native replaced, {bad} mismatches'); sys.exit(1 if bad else 0)
PY
  }
  rep $H/c4/agpft/ovl1/cf $U/ovl-ft-cf stages/B5TL1-500.perlbench_r/stage/bin/native/perlbench_r_base.native $H/perf/cclever/arms/LP64D/exes/perlbench_r.strip.dom || return 1
  rm -rf $U/CF-LPD-ft; bash $H/c4/agpft/make-payload-ft.sh kcf $U/ovl-ft-cf $U/CF-LPD-ft > $U/CF-LPD-ft.make.log 2>&1; echo "CF-LPD-ft rc=$? $(tail -1 $U/CF-LPD-ft.make.log)"
  rep $H/nested/b5b2/fulltest/ovl1/cf $U/ovl-ft-cs stages/B5TL1-500.perlbench_r/stage/bin/native/perlbench_r_base.native $H/perf/cclever/arms/LP64DA/exes/perlbench_r.strip.dom || return 1
  rm -rf $U/CS-LPD-ft; bash $H/nested/b5b2/fulltest/make-payload-ft.sh kcs $U/ovl-ft-cs $U/CS-LPD-ft > $U/CS-LPD-ft.make.log 2>&1; echo "CS-LPD-ft rc=$? $(tail -1 $U/CS-LPD-ft.make.log)"
  rep $H/c4/x264fix/campimg/ovl $U/ovl-x264w stages/B5TL1-525.x264_r/stage/bin/native/x264_r_base.native $H/c4/lp64d/x264w/LP64DA/x264_r.strip.dom || return 1
  for a in CF:fpga-final CS:fpga-final-spatial; do p=${a%%:*} tree=${a##*:}
    FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $H/trapk/$tree/make-payload.sh $U/ovl-x264w $U/$p-LPD-x264w > $U/$p-LPD-x264w.make.log 2>&1
    echo "$p-LPD-x264w rc=$? $(tail -1 $U/$p-LPD-x264w.make.log)"; done
  echo BUILD-FTX-END
}
main "$@"; exit
