#!/bin/bash
# build-dollar0.sh (nested lane, 2026-11-30): perlbench with the $0 compatibility edit (dollar0.py, an experiment arm,
# never a port script), built as build-ports.sh builds perl-stock and perl-full (B5TL1's own tree, its compile.txt and
# link.txt, llvm-c9, the B5TL1 SDK). Arms:
#   perl-d00     perl-stock's tree plus dollar0.py, no new define: the replay control; its image must be byte-identical
#                to perl-stock's (= B5TL1's 4ce92612 / f3c8c80d), so the edit changes nothing unless asked
#   perl-d0      the same tree with -DPERL_CAPSTONE_DOLLAR0_ARGV0_ONLY
#   perl-fulld0  perl-full's tree plus dollar0.py, perl-full's defines and -DPERL_CAPSTONE_DOLLAR0_ARGV0_ONLY
# Each edited tree must equal its source tree except perl.c; each image is scanned with scan_illegal.py.
main() {
  set -u
  for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
  export CAPSTONE_LLVM_BIN=<hdd>/capstone/llvm-c9/bin
  local X=<hdd>/capstone/nested/b5b2/ports T=<hdd>/capstone/perf/cclever/arms/B5TL1
  local OC=<hdd>/capstone/llvm-c4/bin/llvm-objcopy SCAN=<hdd>/capstone/nested/b5b2/scan_illegal.py
  local KS="--strip-all --keep-section=.capstone_virtual --keep-section=.capstone_application --keep-section=.capstone_domreq"
  local PIN="taskset -c 16-27,48-59 nice -n 10" R=$X/dollar0
  { echo "compiler $($CAPSTONE_LLVM_BIN/clang --version | head -1)"; sha256sum $CAPSTONE_LLVM_BIN/clang $T/sdk/capstone-cc $X/oneop-shim.h \
      $X/inc/capstone/* $R/dollar0.py $X/exes/perl-stock.full $X/exes/perl-full.full; } > $R/inputs.txt
  for arm in ${ARMS:-perl-d00 perl-d0 perl-fulld0}; do
    local D=$X/$arm exe=perlbench_r src=perl-stock
    [ $arm = perl-fulld0 ] && src=perl-full
    [ -e $D ] && { echo "$D exists"; return 2; }
    cp -a $X/$src $D && find $D -name '*.o' -type f -delete && rm -f $D/$exe $D/fail $D/compile-arm.err $D/compile-arm.txt || return 1
    python3 $R/dollar0.py $D > $D/dollar0.log 2>&1 || { echo "$arm DOLLAR0-FAIL"; tail -3 $D/dollar0.log; return 1; }
    local nd; nd=$(diff -rq $D $X/$src | command grep -a -v -E '\.o |\.o$|perlbench_r|\.log|fail|compile-arm' | command grep -a -v -E '/perl\.c ' | wc -l)
    [ "$nd" = 0 ] || { echo "$arm: $nd files differ from $src beyond perl.c"; diff -rq $D $X/$src | head; return 1; }
    local defs=""
    [ $src = perl-full ] && defs="-DPERL_CAPSTONE_SUBLET -DPERL_CAPSTONE_SUBLET_BODIES -DPERL_CAPSTONE_SUBLET_HE -DPERL_CAPSTONE_SUBLET_OPS -include $X/oneop-shim.h -I$X/inc"
    [ $arm = perl-d00 ] || defs="$defs -DPERL_CAPSTONE_DOLLAR0_ARGV0_ONLY"
    python3 - $D "$defs" <<'PY' || return 1
import sys
d, defs = sys.argv[1:3]
defs = defs.strip()
L = open(d + '/compile.txt').read().splitlines()
out = []
for l in L:
    if not l.strip(): continue
    assert l.count(' -c -o ') == 1, l[:120]
    out.append(l.replace(' -c -o ', ' ' + defs + ' -c -o ', 1) if defs else l)
open(d + '/compile-arm.txt', 'w').write('\n'.join(out) + '\n')
print('compile-arm.txt', len(out), 'lines, defs [%s]' % defs)
PY
    ( cd $D && $PIN xargs -a compile-arm.txt -d '\n' -P 11 -n 1 bash -c 'eval "$1" > /dev/null 2>> compile-arm.err || echo "FAIL $1"' _ > fail )
    [ -s $D/fail ] && { echo "$arm COMPILE-FAIL $(wc -l < $D/fail)"; head -c 300 $D/fail; command grep -a error $D/compile-arm.err | head -5; return 1; }
    ( cd $D && $PIN bash -e link.txt > link.log 2>&1 ) || { echo "$arm LINK-FAIL"; tail -5 $D/link.log; return 1; }
    cp $D/$exe $X/exes/$arm.full && $OC $KS $X/exes/$arm.full $X/exes/$arm.strip.dom || return 1
    python3 $SCAN $X/exes/$arm.full > $X/exes/$arm.scan 2>&1; local sc=$?
    echo "$arm $(wc -l < $D/compile-arm.txt) compiles; strip $(sha256sum < $X/exes/$arm.strip.dom | cut -c1-16) full $(sha256sum < $X/exes/$arm.full | cut -c1-16); scan rc=$sc $(tail -1 $X/exes/$arm.scan | cut -c1-120)"
  done
  if cmp -s $X/exes/perl-d00.full $X/exes/perl-stock.full; then echo "REPLAY perl-d00 == perl-stock"; else echo "REPLAY-DIFFERS perl-d00 != perl-stock"; fi
  echo DOLLAR0-DONE
}
main "$@"; exit
