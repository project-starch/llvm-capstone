#!/bin/bash
# build-natives.sh (nested lane, 2026-12-11): the two own-allocator ports on the Optimized (VC4K-C) footing, for
# runtime's CF-SC-LPF-gtrpool and CF-SC-LPF-ftsv. Each arm is the compiler lane's LPF build tree
# (perf/cclever/arms/LPF/spec/<bench>, copied read-only), every .o deleted, recompiled with that tree's own
# compile.txt and link.txt, so the compiler (LPF/sdk/capstone-cc -> llvm-parity clang, lp64d SDK) and every option
# (incl. -capstone-no-pre-lla -capstone-cap-addr-trunc-free) are LPF's. Stripped as build-arm.sh strips. Arms:
#   perl-stock  LPF's tree unchanged: replay control, must give LPF's ba409ffa4881319e
#   perl-heads  port-sv-heads.py + fix-lookup.py + fix-lookup-pages.py (the P1 port, cbd14ff6b5c4's prot6),
#               -DPERL_CAPSTONE_SUBLET -include oneop-shim.h -I inc on every compile line; sources == fx2/prot6
#   gcc-stock   LPF's tree unchanged: replay control, must give LPF's f4177e47e7f5dfbe
#   gcc-fix     fix-stale.py + port-alloc-pool.py, no define (P1's stock arm: the df_insn_rescan fix only)
#   gcc-pool    gcc-fix + -DGCC_CAPSTONE_POOL -include oneop-shim.h -I inc on alloc-pool.c's line (P1's protected arm)
main() {
  set -u
  for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
  local H=<hdd>/capstone; local X=$H/nested/lpfports T=$H/perf/cclever/arms/LPF
  local P=$H/wt-nested/capstone/ports/spec-cpu2017/own-allocators/500.perlbench_r GP=$H/nested/gcc/pool
  local SH=$H/nested/b5b2/ports/oneop-shim.h INC=$H/nested/b5b2/ports/inc TW=$H/nested/perlspec/fx2/prot6
  local OC=$H/llvm-c4/bin/llvm-objcopy SCAN=$H/nested/b5b2/scan_illegal.py
  local KS="--strip-all --keep-section=.capstone_virtual --keep-section=.capstone_application --keep-section=.capstone_domreq"
  local PIN="taskset -c 16-27,48-59 nice -n 10"
  mkdir -p $X/exes
  { echo "compiler $(python3 -c "import json;print(json.load(open('$T/sdk/sdk.json'))['cc'])")"; $(python3 -c "import json;print(json.load(open('$T/sdk/sdk.json'))['cc'])") --version | head -1
    sha256sum $T/sdk/capstone-cc $T/sdk/sdk.json $T/extra-flags $SH $INC/capstone/* $P/port-sv-heads.py $P/fix-lookup.py $P/fix-lookup-pages.py $GP/port-alloc-pool.py $GP/fix-stale.py; } > $X/inputs.txt
  for arm in ${ARMS:-perl-stock gcc-stock perl-heads gcc-fix gcc-pool}; do
    local bench exe D=$X/$arm want=""
    case $arm in perl-*) bench=500.perlbench_r exe=perlbench_r;; gcc-*) bench=502.gcc_r exe=cpugcc_r;; esac
    case $arm in perl-stock) want=ba409ffa4881319e;; gcc-stock) want=f4177e47e7f5dfbe;; esac
    [ -e $D ] && { echo "$D exists"; return 2; }
    cp -a $T/spec/$bench $D && find $D -name '*.o' -type f -delete && rm -f $D/$exe || return 1
    local defs="" only=""
    case $arm in
      perl-heads)
        python3 $P/port-sv-heads.py $D > $D/port.log 2>&1 && python3 $P/fix-lookup.py $D/sv.c >> $D/port.log 2>&1 && \
        python3 $P/fix-lookup-pages.py $D/sv.c >> $D/port.log 2>&1 || { echo "$arm PORT-FAIL"; tail -3 $D/port.log; return 1; }
        local nd; nd=$(diff -rq $D $TW 2>/dev/null | command grep -a -v -E '\.o |\.o$|perlbench_r|Makefile.spec|\.log|\.lst|\.txt|\.cmd|\.sha256|fx-|compiler-version|make\.out|Only in' | wc -l)
        [ "$nd" = 0 ] || { echo "$arm: $nd source files differ from fx2/prot6"; diff -rq $D $TW | command grep -a -v -E '\.o |\.o$|perlbench_r|Makefile.spec|\.log|\.lst|\.txt|\.cmd|\.sha256|fx-|compiler-version|make\.out|Only in' | head; return 1; }
        defs="-DPERL_CAPSTONE_SUBLET -include $SH -I$INC";;
      gcc-fix|gcc-pool)
        python3 $GP/fix-stale.py $D > $D/port.log 2>&1 && python3 $GP/port-alloc-pool.py $D >> $D/port.log 2>&1 || { echo "$arm PORT-FAIL"; tail -3 $D/port.log; return 1; }
        [ $arm = gcc-pool ] && { defs="-DGCC_CAPSTONE_POOL -include $SH -I$INC"; only=alloc-pool.o; };;
    esac
    python3 - $D "$defs" "$only" <<'PY' || return 1
import sys
d, defs, only = sys.argv[1:4]
L = open(d + '/compile.txt').read().splitlines()
out = []; hit = 0
for l in L:
    if not l.strip(): continue
    assert l.count(' -c -o ') == 1, l[:120]
    if defs and (not only or ' -c -o %s ' % only in l):
        l = l.replace(' -c -o ', ' ' + defs + ' -c -o ', 1); hit += 1
    out.append(l)
assert not defs or hit == (1 if only else len(out)), (hit, len(out))
open(d + '/compile-arm.txt', 'w').write('\n'.join(out) + '\n')
print('compile-arm.txt', len(out), 'lines, defs [%s] on %d' % (defs, hit))
PY
    ( cd $D && $PIN xargs -a compile-arm.txt -d '\n' -P 11 -n 1 bash -c 'eval "$1" > /dev/null 2>> compile-arm.err || echo "FAIL $1"' _ > fail )
    [ -s $D/fail ] && { echo "$arm COMPILE-FAIL $(wc -l < $D/fail)"; head -c 300 $D/fail; command grep -a error $D/compile-arm.err | head -5; return 1; }
    ( cd $D && $PIN bash -e link.txt > link.log 2>&1 ) || { echo "$arm LINK-FAIL"; tail -5 $D/link.log; return 1; }
    cp $D/$exe $X/exes/$arm.full && $OC $KS $X/exes/$arm.full $X/exes/$arm.strip.dom || return 1
    python3 $SCAN $X/exes/$arm.full > $X/exes/$arm.scan 2>&1; local sc=$?
    local h; h=$(sha256sum < $X/exes/$arm.strip.dom | cut -c1-16)
    echo "$arm $(wc -l < $D/compile-arm.txt) compiles; strip $h full $(sha256sum < $X/exes/$arm.full | cut -c1-16); scan rc=$sc $(tail -1 $X/exes/$arm.scan | sed 's/^[^:]*: //' | cut -c1-200)"
    [ -n "$want" ] && { [ "$h" = "$want" ] && echo "$arm REPLAY-EQUAL $want" || { echo "$arm REPLAY-DIFFERS: $h, want $want"; return 1; }; }
  done
  echo NATIVES-DONE
}
main "$@"; exit
